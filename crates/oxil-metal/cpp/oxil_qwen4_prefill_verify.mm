#import "oxil_qwen4_prefill.hpp"
#import "oxil_qgemm.hpp"
#import "shaders/qwen4_gdn_prefill.hpp"
#import "shaders/qwen4_moe_prefill.hpp"
#import "shaders/qwen4_qsa_prefill.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

std::atomic<bool> g_q4_pre_nax_done{false};
std::atomic<bool> g_q4_pre_nax_gdn_ok{false};
std::atomic<bool> g_q4_pre_nax_moe_ok{false};
std::once_flag g_q4_pre_nax_once;

bool q4_prefill_nax_env_disabled() noexcept {
  const char* v = std::getenv("OXIL_NO_Q4_PREFILL_NAX");
  return (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0);
}

inline BufRef mk_te_buf(id<MTLBuffer> b, std::size_t off = 0u) {
  return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off, 0};
}

inline std::uint16_t f32_to_bf16_te(float v) noexcept {
  std::uint32_t u = 0u;
  std::memcpy(&u, &v, 4u);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}

inline float bf16_to_f32_te(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &u, 4u);
  return v;
}

struct RngTe {
  std::uint64_t s = 0xE7A4C0FFEE123456ULL;
  std::uint64_t next() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return s;
  }
  float next_f() noexcept {
    return (static_cast<float>((next() >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
  std::uint8_t next_u8() noexcept { return static_cast<std::uint8_t>(next() >> 56); }
};

void compile_check_te(
    id<MTLDevice> dev, const std::string& src, const char* tag, std::uint32_t lv,
    const std::vector<const char*>& fns) {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  if (lv >= 40u) {
#if OXIL_HAS_METAL4_SDK
    if (@available(macOS 26.2, *)) {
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
    throw std::runtime_error(
        std::string("Track E MSL compile failed (") + tag + "): " +
        (err ? err.localizedDescription.UTF8String : "unknown"));
  }
  for (const char* fn : fns) {
    if (![lib newFunctionWithName:[NSString stringWithUTF8String:fn]]) {
      throw std::runtime_error(std::string("Track E missing MSL fn ") + fn + " in " + tag);
    }
  }
}

void attach_test_res(
    id<MTLDevice> dev, OxilCommandStream& stream, const std::vector<id<MTLBuffer>>& bufs,
    id<MTLResidencySet> __strong* out_set) {
  *out_set = nil;
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    if (OxilContext::instance().caps().has_residency_set) {
      MTLResidencySetDescriptor* desc = [[MTLResidencySetDescriptor alloc] init];
      desc.initialCapacity = static_cast<NSUInteger>(bufs.size() + 4u);
      NSError* err = nil;
      id<MTLResidencySet> rset = [dev newResidencySetWithDescriptor:desc error:&err];
      if (rset) {
        for (id<MTLBuffer> b : bufs) if (b) [rset addAllocation:b];
        stream.add_internal_residency(rset);
        [rset commit];
        stream.use_residency_set(rset);
        *out_set = rset;
      }
    }
  }
#else
  (void)dev; (void)stream; (void)bufs;
#endif
}

void release_test_res(id<MTLResidencySet> rset) {
#if OXIL_HAS_METAL32_SDK
  if (@available(macOS 15.0, *)) {
    if (rset) { [rset removeAllAllocations]; [rset commit]; }
  }
#else
  (void)rset;
#endif
}

void verify_track_e_nax_compile(id<MTLDevice> dev) {
  for (bool f16 : {false, true}) {
    const std::string suf = f16 ? "_f16" : "_bf16";
    compile_check_te(
        dev, build_qwen4_gdn_prefill_nax_source(f16), ("gdn_pre_nax" + suf).c_str(), 40u,
        {"oxil_q4_gdn_scan_blk16_nax"});
    for (int bits : {0, 4, 6, 8}) {
      compile_check_te(
          dev, build_qwen4_moe_prefill_nax_source(f16, bits, 64),
          ("moe_pre_nax_b" + std::to_string(bits) + suf).c_str(), 40u,
          {"oxil_q4_moe_prefill_gu_nax", "oxil_q4_moe_prefill_down_nax"});
    }
  }
}

id<MTLBuffer> mk_te_shared(id<MTLDevice> dev, std::size_t bytes) {
  id<MTLBuffer> b = [dev newBufferWithLength:std::max<std::size_t>(bytes, 256u) options:MTLResourceStorageModeShared];
  if (!b) throw std::runtime_error("Track E shared buffer alloc failed");
  std::memset(b.contents, 0, b.length);
  return b;
}

void fill_te_gdn_inputs(
    RngTe& rng, std::uint32_t M, std::uint32_t HK, std::uint32_t HV, std::uint32_t D,
    id<MTLBuffer> q_b, id<MTLBuffer> k_b, id<MTLBuffer> v_b, id<MTLBuffer> g_b, id<MTLBuffer> bt_b, id<MTLBuffer> st_b) {
  auto* qp = static_cast<std::uint16_t*>(q_b.contents), *kp = static_cast<std::uint16_t*>(k_b.contents);
  auto* vp = static_cast<std::uint16_t*>(v_b.contents), *bp = static_cast<std::uint16_t*>(bt_b.contents);
  auto* gp = static_cast<float*>(g_b.contents), *stp = static_cast<float*>(st_b.contents);
  std::vector<float> qv(D), kv(D);
  for (std::uint32_t t = 0u; t < M; ++t) {
    for (std::uint32_t h = 0u; h < HK; ++h) {
      double nq = 0.0, nk = 0.0;
      for (std::uint32_t d = 0u; d < D; ++d) { qv[d] = rng.next_f(); kv[d] = rng.next_f(); nq += qv[d] * qv[d]; nk += kv[d] * kv[d]; }
      const float iq = 1.0f / std::sqrt(static_cast<float>(nq * D) + 1e-6f), ik = 1.0f / std::sqrt(static_cast<float>(nk) + 1e-6f);
      for (std::uint32_t d = 0u; d < D; ++d) {
        qp[(t * HK + h) * D + d] = f32_to_bf16_te(qv[d] * iq);
        kp[(t * HK + h) * D + d] = f32_to_bf16_te(kv[d] * ik);
      }
    }
    for (std::uint32_t h = 0u; h < HV; ++h) {
      gp[t * HV + h] = 0.70f + 0.28f * std::fabs(rng.next_f());
      bp[t * HV + h] = f32_to_bf16_te(0.05f + 0.85f * std::fabs(rng.next_f()));
      for (std::uint32_t d = 0u; d < D; ++d) vp[(t * HV + h) * D + d] = f32_to_bf16_te(rng.next_f() * 0.5f);
    }
  }
  for (std::size_t i = 0u; i < std::size_t(HV) * D * D; ++i) stp[i] = rng.next_f() * 0.1f;
}

void fill_te_q4(RngTe& rng, id<MTLBuffer> wb, id<MTLBuffer> sb, id<MTLBuffer> bb, std::size_t rows, std::size_t cols, std::size_t gs) {
  auto* wp = static_cast<std::uint8_t*>(wb.contents);
  auto* sp = static_cast<std::uint16_t*>(sb.contents), *bp = static_cast<std::uint16_t*>(bb.contents);
  for (std::size_t i = 0u; i < rows * (cols / 2u); ++i) wp[i] = rng.next_u8();
  for (std::size_t i = 0u; i < rows * (cols / gs); ++i) {
    sp[i] = f32_to_bf16_te(0.01f + 0.02f * std::fabs(rng.next_f()));
    bp[i] = f32_to_bf16_te(-0.15f * std::fabs(rng.next_f()));
  }
}

void verify_track_e_gdn_wy(id<MTLDevice> dev, bool prefer_m4) {
  constexpr std::uint32_t HK = 2u, HV = 4u, D = 128u;
  RngTe rng;
  struct Q4GdnPreP { std::uint32_t L, HK, HV, D, has_state, probe_at_t, start_tok, total_L; };

  for (std::uint32_t M : {16u, 17u, 32u, 64u}) {
    const std::uint32_t probe_t = (M >= 32u) ? 32u : 0u;
    const std::uint32_t n_blks = (M + 15u) / 16u;
    id<MTLBuffer> q_b = mk_te_shared(dev, M * HK * D * 2u), k_b = mk_te_shared(dev, M * HK * D * 2u);
    id<MTLBuffer> v_b = mk_te_shared(dev, M * HV * D * 2u), g_b = mk_te_shared(dev, M * HV * 4u);
    id<MTLBuffer> bt_b = mk_te_shared(dev, M * HV * 2u), sol_b = mk_te_shared(dev, HV * n_blks * 544u * 4u);
    id<MTLBuffer> st_b = mk_te_shared(dev, HV * D * D * 4u), out_b = mk_te_shared(dev, M * HV * D * 2u);
    id<MTLBuffer> seam_b = mk_te_shared(dev, HV * D * D * 4u);
    fill_te_gdn_inputs(rng, M, HK, HV, D, q_b, k_b, v_b, g_b, bt_b, st_b);
    const auto* qp = static_cast<const std::uint16_t*>(q_b.contents);
    const auto* kp = static_cast<const std::uint16_t*>(k_b.contents);
    const auto* vp = static_cast<const std::uint16_t*>(v_b.contents);
    const auto* gp = static_cast<const float*>(g_b.contents);
    const auto* bp = static_cast<const std::uint16_t*>(bt_b.contents);
    const auto* stp = static_cast<const float*>(st_b.contents);

    // CPU FP64 ground truth recurrence + seam snapshot at `probe_t`.
    std::vector<double> st_ref(HV * D * D), st_seam_ref(HV * D * D, 0.0);
    for (std::size_t i = 0u; i < st_ref.size(); ++i) st_ref[i] = double(stp[i]);
    std::vector<double> out_ref(M * HV * D, 0.0);
    for (std::uint32_t t = 0u; t < M; ++t) {
      for (std::uint32_t hv = 0u; hv < HV; ++hv) {
        const std::uint32_t kh = hv / (HV / HK);
        const double gv = double(gp[t * HV + hv]);
        const double bv = double(bf16_to_f32_te(bp[t * HV + hv]));
        for (std::uint32_t dv = 0u; dv < D; ++dv) {
          double* row = &st_ref[(hv * D + dv) * D];
          double kv_dot = 0.0;
          for (std::uint32_t dk = 0u; dk < D; ++dk) {
            row[dk] *= gv;
            kv_dot += row[dk] * double(bf16_to_f32_te(kp[(t * HK + kh) * D + dk]));
          }
          const double delta = (double(bf16_to_f32_te(vp[(t * HV + hv) * D + dv])) - kv_dot) * bv;
          double o_acc = 0.0;
          for (std::uint32_t dk = 0u; dk < D; ++dk) {
            row[dk] += delta * double(bf16_to_f32_te(kp[(t * HK + kh) * D + dk]));
            o_acc += row[dk] * double(bf16_to_f32_te(qp[(t * HK + kh) * D + dk]));
          }
          out_ref[(t * HV + hv) * D + dv] = o_acc;
        }
      }
      if (probe_t > 0u && t + 1u == probe_t) st_seam_ref = st_ref;
    }

    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
    id<MTLResidencySet> rset = nil;
    attach_test_res(dev, stream, {q_b, k_b, v_b, g_b, bt_b, sol_b, st_b, out_b, seam_b}, &rset);
    Q4GdnPreP p{M, HK, HV, D, 1u, probe_t, 0u, M};
    stream.set_pipeline(get_q4_gdn_prefill_pso("oxil_q4_gdn_solve_blk16", false));
    stream.set_buffer(mk_te_buf(q_b), 0); stream.set_buffer(mk_te_buf(k_b), 1);
    stream.set_buffer(mk_te_buf(g_b), 2); stream.set_buffer(mk_te_buf(bt_b), 3);
    stream.set_buffer(mk_te_buf(sol_b), 4); stream.set_bytes(&p, sizeof(p), 5);
    stream.dispatch(MTLSizeMake(HK, n_blks, 1), MTLSizeMake(128, 1, 1));
    stream.barrier();

    const bool use_nax = stream.using_metal4() && oxil_q4_prefill_nax_gdn_ok();
    stream.set_pipeline(use_nax
        ? get_q4_gdn_prefill_nax_pso("oxil_q4_gdn_scan_blk16_nax", false)
        : get_q4_gdn_prefill_pso("oxil_q4_gdn_scan_blk16_alu", false));
    stream.set_buffer(mk_te_buf(q_b), 0); stream.set_buffer(mk_te_buf(k_b), 1);
    stream.set_buffer(mk_te_buf(v_b), 2); stream.set_buffer(mk_te_buf(sol_b), 3);
    stream.set_buffer(mk_te_buf(st_b), 4); stream.set_buffer(mk_te_buf(out_b), 5);
    stream.set_buffer(mk_te_buf(st_b), 6); stream.set_buffer(mk_te_buf(seam_b), 7);
    stream.set_bytes(&p, sizeof(p), 8);
    stream.dispatch(MTLSizeMake(use_nax ? 2u : 4u, HV, 1), MTLSizeMake(128, 1, 1));
    stream.commit_and_wait();
    release_test_res(rset);

    const auto* op = static_cast<const std::uint16_t*>(out_b.contents);
    double err2 = 0.0, ref2 = 0.0, max_o = 0.0, max_s = 0.0, max_sm = 0.0;
    for (std::size_t i = 0u; i < out_ref.size(); ++i) {
      const double d = double(bf16_to_f32_te(op[i])) - out_ref[i];
      err2 += d * d; ref2 += out_ref[i] * out_ref[i];
      max_o = std::max(max_o, std::fabs(d));
    }
    for (std::size_t i = 0u; i < st_ref.size(); ++i) {
      max_s = std::max(max_s, std::fabs(double(stp[i]) - st_ref[i]));
    }
    if (probe_t > 0u) {
      const auto* smp = static_cast<const float*>(seam_b.contents);
      for (std::size_t i = 0u; i < st_seam_ref.size(); ++i) {
        max_sm = std::max(max_sm, std::fabs(double(smp[i]) - st_seam_ref[i]));
      }
    }
    const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
    if (!(rel < 8e-3) || !(max_s < 5e-4) || !(max_sm < 5e-4)) {
      throw std::runtime_error(
          "Track E GDN WY parity failed: M=" + std::to_string(M) +
          " rel_l2=" + std::to_string(rel) + " max_s=" + std::to_string(max_s) +
          " max_seam=" + std::to_string(max_sm));
    }
  }
}

void verify_track_e_qsa_pool_quest_attn(id<MTLDevice> dev, bool prefer_m4) {
  RngTe rng;
  constexpr std::uint32_t M = 65u, COMPRESS = 4u, PB = 16u, D_IDX = 128u;
  struct PoolP {
    std::uint32_t tail_len, add_len, compress, prev_blocks;
    std::int32_t rope_blk_off;
    std::uint32_t start_page, n_pages, page_blk;
    float neg_log2_step, eps;
    std::uint32_t pad0, pad1;
  };
  const float neg_log2_step = static_cast<float>(-std::log2(1000000.0) / 32.0);
  for (std::uint32_t tail_len : {0u, 1u, 3u}) {
    const std::uint32_t new_blks = (tail_len + M) / COMPRESS;
    const std::uint32_t new_pages = new_blks / PB;
    id<MTLBuffer> tail_b = [dev newBufferWithLength:4u * D_IDX * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> raw_b = [dev newBufferWithLength:M * D_IDX * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> ln_b = [dev newBufferWithLength:D_IDX * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> pool_b = [dev newBufferWithLength:(new_blks + 4u) * D_IDX * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> quest_b = [dev newBufferWithLength:std::max(1u, new_pages) * 288u * 2u options:MTLResourceStorageModeShared];

    auto* tp = static_cast<std::uint16_t*>(tail_b.contents);
    auto* rp = static_cast<std::uint16_t*>(raw_b.contents);
    auto* lp = static_cast<std::uint16_t*>(ln_b.contents);
    for (std::size_t i = 0u; i < 4u * D_IDX; ++i) tp[i] = f32_to_bf16_te(rng.next_f());
    for (std::size_t i = 0u; i < M * D_IDX; ++i) rp[i] = f32_to_bf16_te(rng.next_f());
    for (std::size_t i = 0u; i < D_IDX; ++i) lp[i] = f32_to_bf16_te(rng.next_f() * 0.2f);
    std::vector<std::uint16_t> orig_tail(tp, tp + 4u * D_IDX);

    OxilCommandStream stream(prefer_m4, false);
    stream.begin();
    id<MTLResidencySet> rset = nil;
    attach_test_res(dev, stream, {tail_b, raw_b, ln_b, pool_b, quest_b}, &rset);
    PoolP pp{tail_len, M, COMPRESS, 0u, 0, 0u, new_pages, PB, neg_log2_step, 1e-6f, 0u, 0u};
    stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_pool_prefill", false));
    stream.set_buffer(mk_te_buf(tail_b), 0); stream.set_buffer(mk_te_buf(raw_b), 1);
    stream.set_buffer(mk_te_buf(ln_b), 2); stream.set_buffer(mk_te_buf(pool_b), 3);
    stream.set_bytes(&pp, sizeof(pp), 4);
    stream.dispatch(MTLSizeMake((new_blks + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
    stream.barrier();

    stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_tail_commit_prefill", false));
    stream.set_buffer(mk_te_buf(tail_b), 0); stream.set_buffer(mk_te_buf(raw_b), 1);
    stream.set_bytes(&pp, sizeof(pp), 2);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
    if (new_pages > 0u) {
      stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_build_quest_pages", false));
      stream.set_buffer(mk_te_buf(pool_b), 0); stream.set_buffer(mk_te_buf(quest_b), 1);
      stream.set_bytes(&pp, sizeof(pp), 2);
      stream.dispatch(MTLSizeMake((new_pages + 3u) / 4u, 1, 1), MTLSizeMake(128, 1, 1));
    }
    stream.commit_and_wait();
    release_test_res(rset);

    // Verify new tail rows exact bit match + Quest page bounds exact match!
    const std::uint32_t rem = (tail_len + M) - new_blks * COMPRESS;
    for (std::uint32_t r = 0u; r < rem; ++r) {
      const std::uint32_t pos = new_blks * COMPRESS + r;
      for (std::uint32_t d = 0u; d < D_IDX; ++d) {
        const std::uint16_t exp = (pos < tail_len) ? orig_tail[pos * D_IDX + d] : rp[(pos - tail_len) * D_IDX + d];
        if (tp[r * D_IDX + d] != exp) {
          throw std::runtime_error("Track E QSA tail_commit mismatch");
        }
      }
    }
    const auto* plp = static_cast<const std::uint16_t*>(pool_b.contents);
    const auto* qbp = static_cast<const std::uint16_t*>(quest_b.contents);
    for (std::uint32_t pg = 0u; pg < new_pages; ++pg) {
      for (std::uint32_t d = 0u; d < D_IDX; ++d) {
        float mn = 1e30f, mx = -1e30f;
        for (std::uint32_t b = 0u; b < PB; ++b) {
          const float v = bf16_to_f32_te(plp[(pg * PB + b) * D_IDX + d]);
          mn = std::min(mn, v); mx = std::max(mx, v);
        }
        if (std::fabs(bf16_to_f32_te(qbp[pg * 288u + d]) - mn) > 1e-5f ||
            std::fabs(bf16_to_f32_te(qbp[pg * 288u + 128u + d]) - mx) > 1e-5f) {
          throw std::runtime_error("Track E QSA Quest bounds min/max mismatch");
        }
      }
    }
  }

  // Verify tiled dense prefill attention (`M = 17, past = 19, NQ = 8, NKV = 1, D = 256`) vs CPU FP64!
  constexpr std::uint32_t L = 17u, PAST = 19u, CAP = 64u, NQ = 8u, NKV = 1u, D = 256u;
  const std::uint32_t fw = (2u * NQ + 2u * NKV) * D;
  const float scale = 1.0f / std::sqrt(float(D));
  id<MTLBuffer> q_b = [dev newBufferWithLength:NQ * L * D * 2u options:MTLResourceStorageModeShared];
  id<MTLBuffer> k_b = [dev newBufferWithLength:NKV * CAP * D * 2u options:MTLResourceStorageModeShared];
  id<MTLBuffer> v_b = [dev newBufferWithLength:NKV * CAP * D * 2u options:MTLResourceStorageModeShared];
  id<MTLBuffer> f_b = [dev newBufferWithLength:L * fw * 2u options:MTLResourceStorageModeShared];
  id<MTLBuffer> o_b = [dev newBufferWithLength:L * NQ * D * 2u options:MTLResourceStorageModeShared];
  auto* qp = static_cast<std::uint16_t*>(q_b.contents);
  auto* kp = static_cast<std::uint16_t*>(k_b.contents);
  auto* vp = static_cast<std::uint16_t*>(v_b.contents);
  auto* fp = static_cast<std::uint16_t*>(f_b.contents);
  for (std::size_t i = 0u; i < NQ * L * D; ++i) qp[i] = f32_to_bf16_te(rng.next_f() * 0.5f);
  for (std::size_t i = 0u; i < NKV * CAP * D; ++i) {
    kp[i] = f32_to_bf16_te(rng.next_f() * 0.5f);
    vp[i] = f32_to_bf16_te(rng.next_f() * 0.5f);
  }
  for (std::size_t i = 0u; i < L * fw; ++i) fp[i] = f32_to_bf16_te(rng.next_f() * 0.8f);

  struct AttnP { std::uint32_t L, NQ, NKV, D, kv_cap; std::int32_t past_len; float scale; std::uint32_t fused_w; };
  OxilCommandStream stream(prefer_m4, false);
  stream.begin();
  id<MTLResidencySet> rset = nil;
  attach_test_res(dev, stream, {q_b, k_b, v_b, f_b, o_b}, &rset);
  AttnP ap{L, NQ, NKV, D, CAP, std::int32_t(PAST), scale, fw};
  stream.set_pipeline(get_q4_qsa_prefill_pso("oxil_q4_qsa_attn_prefill_dense", false));
  stream.set_buffer(mk_te_buf(q_b), 0); stream.set_buffer(mk_te_buf(k_b), 1);
  stream.set_buffer(mk_te_buf(v_b), 2); stream.set_buffer(mk_te_buf(f_b), 3);
  stream.set_buffer(mk_te_buf(o_b), 4); stream.set_bytes(&ap, sizeof(ap), 5);
  stream.dispatch(MTLSizeMake(1, NKV, (L + 3u) / 4u), MTLSizeMake(512, 1, 1));
  stream.commit_and_wait();
  release_test_res(rset);

  const auto* op = static_cast<const std::uint16_t*>(o_b.contents);
  double max_err = 0.0;
  for (std::uint32_t qi = 0u; qi < L; ++qi) {
    const std::uint32_t q_end = PAST + qi + 1u;
    for (std::uint32_t h = 0u; h < NQ; ++h) {
      std::vector<double> sc(q_end, 0.0);
      double mx = -1e30;
      for (std::uint32_t t = 0u; t < q_end; ++t) {
        double dot = 0.0;
        for (std::uint32_t d = 0u; d < D; ++d) {
          dot += double(bf16_to_f32_te(qp[(h * L + qi) * D + d])) * double(bf16_to_f32_te(kp[t * D + d]));
        }
        sc[t] = dot * double(scale);
        mx = std::max(mx, sc[t]);
      }
      double den = 0.0;
      for (std::uint32_t t = 0u; t < q_end; ++t) { sc[t] = std::exp(sc[t] - mx); den += sc[t]; }
      for (std::uint32_t d = 0u; d < D; ++d) {
        double ov = 0.0;
        for (std::uint32_t t = 0u; t < q_end; ++t) ov += (sc[t] / den) * double(bf16_to_f32_te(vp[t * D + d]));
        const double gv = double(bf16_to_f32_te(fp[qi * fw + h * 2u * D + D + d]));
        const double ref = ov * (1.0 / (1.0 + std::exp(-gv)));
        const double got = double(bf16_to_f32_te(op[(qi * NQ + h) * D + d]));
        max_err = std::max(max_err, std::fabs(got - ref));
      }
    }
  }
  if (!(max_err < 3e-2)) {
    throw std::runtime_error("Track E QSA dense prefill attention parity failed: max_err=" + std::to_string(max_err));
  }
}

void verify_track_e_moe_grouped(id<MTLDevice> dev, bool prefer_m4) {
  RngTe rng;
  constexpr std::uint32_t M = 48u, H = 128u, NI = 64u, NE = 16u, TOPK = 4u, GS = 64u;
  struct MoeP { std::uint32_t M, H, NI, NE, TOPK, has_packed_sg, rt_f16, norm_topk_prob, tile_bm, sh_ni, pad0, pad1; };
  const bool bf16_hw = OxilContext::instance().caps().has_metal32_bfloat;

  id<MTLBuffer> x_b = mk_te_shared(dev, M * H * 2u), xm_b = mk_te_shared(dev, ((M + 7u) & ~7u) * H * 2u);
  id<MTLBuffer> xu_b = mk_te_shared(dev, ((M + 7u) & ~7u) * 4u), rl_b = mk_te_shared(dev, M * (NE + 1u) * 2u);
  id<MTLBuffer> sh_out_b = mk_te_shared(dev, M * H * 2u), sh_g_b = mk_te_shared(dev, M * 2u);
  id<MTLBuffer> tids_b = mk_te_shared(dev, M * TOPK * 4u), tw_b = mk_te_shared(dev, M * TOPK * 4u);
  id<MTLBuffer> td_b = mk_te_shared(dev, (M * TOPK + NE) * 8u), ss_b = mk_te_shared(dev, M * TOPK * 4u);
  id<MTLBuffer> ind_b = mk_te_shared(dev, 64u), act_b = mk_te_shared(dev, M * TOPK * NI * 2u);
  id<MTLBuffer> sl_b = mk_te_shared(dev, M * TOPK * H * 2u), out_b = mk_te_shared(dev, M * H * 2u);
  id<MTLBuffer> gu_w = mk_te_shared(dev, NE * 2u * NI * (H / 2u)), gu_s = mk_te_shared(dev, NE * 2u * NI * (H / GS) * 2u);
  id<MTLBuffer> gu_b = mk_te_shared(dev, NE * 2u * NI * (H / GS) * 2u), dn_w = mk_te_shared(dev, NE * H * (NI / 2u));
  id<MTLBuffer> dn_s = mk_te_shared(dev, NE * H * (NI / GS) * 2u), dn_b = mk_te_shared(dev, NE * H * (NI / GS) * 2u);

  auto* xp = static_cast<std::uint16_t*>(x_b.contents);
  auto* rlp = static_cast<std::uint16_t*>(rl_b.contents);
  auto* shop = static_cast<std::uint16_t*>(sh_out_b.contents);
  for (std::size_t i = 0u; i < M * H; ++i) {
    xp[i] = f32_to_bf16_te(rng.next_f() * ((i % 37u == 0u) ? 40.0f : 0.4f));
    shop[i] = f32_to_bf16_te(rng.next_f() * 0.3f);
  }
  for (std::size_t i = 0u; i < M * (NE + 1u); ++i) rlp[i] = f32_to_bf16_te(rng.next_f() * 1.2f);
  fill_te_q4(rng, gu_w, gu_s, gu_b, NE * 2u * NI, H, GS);
  fill_te_q4(rng, dn_w, dn_s, dn_b, NE * H, NI, GS);

  OxilCommandStream stream(prefer_m4, false);
  stream.begin();
  id<MTLResidencySet> rset = nil;
  attach_test_res(dev, stream, {x_b, xm_b, xu_b, rl_b, sh_out_b, sh_g_b, tids_b, tw_b, td_b, ss_b,
                                ind_b, act_b, sl_b, out_b, gu_w, gu_s, gu_b, dn_w, dn_s, dn_b}, &rset);
  if (!bf16_hw) {
    encode_prescale_x(stream, mk_te_buf(x_b), mk_te_buf(xm_b), mk_te_buf(xu_b), M, H, false);
    stream.barrier();
  }
  MoeP mp{M, H, NI, NE, TOPK, 1u, 0u, 1u, 32u, NI, 0u, 0u};
  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_route", false, 4u, GS));
  stream.set_buffer(mk_te_buf(rl_b), 0); stream.set_buffer(mk_te_buf(rl_b), 1);
  stream.set_buffer(mk_te_buf(tids_b), 2); stream.set_buffer(mk_te_buf(tw_b), 3);
  stream.set_buffer(mk_te_buf(sh_g_b), 4); stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake(1, (M + 7u) / 8u, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_bucket", false, 4u, GS));
  stream.set_buffer(mk_te_buf(tids_b), 0); stream.set_buffer(mk_te_buf(td_b), 1);
  stream.set_buffer(mk_te_buf(ss_b), 2); stream.set_buffer(mk_te_buf(ind_b), 3);
  stream.set_bytes(&mp, sizeof(mp), 4);
  stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_gu_mma", false, 4u, GS));
  stream.set_buffer(bf16_hw ? mk_te_buf(x_b) : mk_te_buf(xm_b), 0);
  stream.set_buffer(bf16_hw ? mk_te_buf(x_b) : mk_te_buf(xu_b), 1);
  stream.set_buffer(mk_te_buf(gu_w), 2); stream.set_buffer(mk_te_buf(gu_s), 3);
  stream.set_buffer(mk_te_buf(gu_b), 4); stream.set_buffer(mk_te_buf(td_b), 5);
  stream.set_buffer(mk_te_buf(ss_b), 6); stream.set_buffer(mk_te_buf(act_b), 7);
  stream.set_bytes(&mp, sizeof(mp), 8);
  stream.dispatch_indirect(mk_te_buf(ind_b, 0u), MTLSizeMake(128, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_down_mma", false, 4u, GS));
  stream.set_buffer(mk_te_buf(act_b), 0);
  stream.set_buffer(mk_te_buf(dn_w), 1); stream.set_buffer(mk_te_buf(dn_s), 2);
  stream.set_buffer(mk_te_buf(dn_b), 3); stream.set_buffer(mk_te_buf(td_b), 4);
  stream.set_buffer(mk_te_buf(ss_b), 5); stream.set_buffer(mk_te_buf(sl_b), 6);
  stream.set_bytes(&mp, sizeof(mp), 7);
  stream.dispatch_indirect(mk_te_buf(ind_b, 16u), MTLSizeMake(128, 1, 1));
  stream.barrier();

  stream.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_combine", false, 4u, GS));
  stream.set_buffer(mk_te_buf(sl_b), 0); stream.set_buffer(mk_te_buf(tw_b), 1);
  stream.set_buffer(mk_te_buf(sh_out_b), 2); stream.set_buffer(mk_te_buf(sh_g_b), 3);
  stream.set_buffer(mk_te_buf(out_b), 4); stream.set_bytes(&mp, sizeof(mp), 5);
  stream.dispatch(MTLSizeMake((H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
  stream.commit_and_wait();
  release_test_res(rset);

  // CPU FP64 reference using routed `(topk_ids, topk_w)` + exact dequant.
  const auto* tidp = static_cast<const std::uint32_t*>(tids_b.contents);
  const auto* twp = static_cast<const float*>(tw_b.contents);
  const auto* gwp = static_cast<const std::uint8_t*>(gu_w.contents);
  const auto* gsp = static_cast<const std::uint16_t*>(gu_s.contents);
  const auto* gbp = static_cast<const std::uint16_t*>(gu_b.contents);
  const auto* dwp = static_cast<const std::uint8_t*>(dn_w.contents);
  const auto* dsp = static_cast<const std::uint16_t*>(dn_s.contents);
  const auto* dbp = static_cast<const std::uint16_t*>(dn_b.contents);
  const auto* outp = static_cast<const std::uint16_t*>(out_b.contents);
  auto deq4 = [&](const std::uint8_t* w, const std::uint16_t* s, const std::uint16_t* b,
                  std::size_t row, std::size_t k, std::size_t cols) -> double {
    const std::uint8_t byte = w[row * (cols / 2u) + (k >> 1u)];
    const double q = double((k & 1u) ? (byte >> 4u) : (byte & 0xFu));
    const std::size_t g = k / GS;
    return q * double(bf16_to_f32_te(s[row * (cols / GS) + g])) + double(bf16_to_f32_te(b[row * (cols / GS) + g]));
  };
  double err2 = 0.0, ref2 = 0.0;
  for (std::uint32_t t = 0u; t < M; ++t) {
    std::vector<double> acc(H, 0.0);
    for (std::uint32_t j = 0u; j < TOPK; ++j) {
      const std::uint32_t e = tidp[t * TOPK + j];
      const double wj = double(twp[t * TOPK + j]);
      std::vector<double> act(NI, 0.0);
      for (std::uint32_t c = 0u; c < NI; ++c) {
        double gv = 0.0, uv = 0.0;
        for (std::uint32_t k = 0u; k < H; ++k) {
          const double xv = double(bf16_to_f32_te(xp[t * H + k]));
          gv += xv * deq4(gwp, gsp, gbp, e * 2u * NI + c, k, H);
          uv += xv * deq4(gwp, gsp, gbp, e * 2u * NI + NI + c, k, H);
        }
        act[c] = (gv / (1.0 + std::exp(-gv))) * uv;
      }
      for (std::uint32_t h = 0u; h < H; ++h) {
        double dv = 0.0;
        for (std::uint32_t c = 0u; c < NI; ++c) dv += act[c] * deq4(dwp, dsp, dbp, e * H + h, c, NI);
        acc[h] += dv * wj;
      }
    }
    const double sgv = double(bf16_to_f32_te(rlp[t * (NE + 1u) + NE]));
    const double gate = 1.0 / (1.0 + std::exp(-sgv));
    for (std::uint32_t h = 0u; h < H; ++h) {
      const double ref = acc[h] + gate * double(bf16_to_f32_te(shop[t * H + h]));
      const double got = double(bf16_to_f32_te(outp[t * H + h]));
      err2 += (got - ref) * (got - ref);
      ref2 += ref * ref;
    }
  }
  const double rel = std::sqrt(err2 / std::max(ref2, 1e-12));
  if (!(rel < 1.2e-2)) {
    throw std::runtime_error("Track E grouped MoE parity failed: rel_l2=" + std::to_string(rel));
  }
}

bool selftest_q4_prefill_gdn_nax(id<MTLDevice> dev) {
  constexpr std::uint32_t M = 32u, HK = 2u, HV = 4u, D = 128u, n_blks = (M + 15u) / 16u;
  struct Q4GdnPreP { std::uint32_t L, HK, HV, D, has_state, probe_at_t, start_tok, total_L; };
  RngTe rng{0x6D4A1F2B3C9E7103ULL};
  id<MTLBuffer> q_b = mk_te_shared(dev, M * HK * D * 2u), k_b = mk_te_shared(dev, M * HK * D * 2u);
  id<MTLBuffer> v_b = mk_te_shared(dev, M * HV * D * 2u), g_b = mk_te_shared(dev, M * HV * 4u);
  id<MTLBuffer> bt_b = mk_te_shared(dev, M * HV * 2u), sol_b = mk_te_shared(dev, HV * n_blks * 544u * 4u);
  id<MTLBuffer> st_nax = mk_te_shared(dev, HV * D * D * 4u), st_alu = mk_te_shared(dev, HV * D * D * 4u);
  id<MTLBuffer> out_nax = mk_te_shared(dev, M * HV * D * 2u), out_alu = mk_te_shared(dev, M * HV * D * 2u);
  fill_te_gdn_inputs(rng, M, HK, HV, D, q_b, k_b, v_b, g_b, bt_b, st_nax);
  std::memcpy(st_alu.contents, st_nax.contents, HV * D * D * 4u);

  OxilCommandStream st(true, false);
  if (!st.using_metal4()) return false;
  id<MTLResidencySet> rset = nil;
  try {
    st.begin();
    attach_test_res(dev, st, {q_b, k_b, v_b, g_b, bt_b, sol_b, st_nax, st_alu, out_nax, out_alu}, &rset);
    Q4GdnPreP p{M, HK, HV, D, 1u, 0u, 0u, M};
    st.set_pipeline(get_q4_gdn_prefill_pso("oxil_q4_gdn_solve_blk16", false));
    st.set_buffer(mk_te_buf(q_b), 0); st.set_buffer(mk_te_buf(k_b), 1); st.set_buffer(mk_te_buf(g_b), 2);
    st.set_buffer(mk_te_buf(bt_b), 3); st.set_buffer(mk_te_buf(sol_b), 4); st.set_bytes(&p, sizeof(p), 5);
    st.dispatch(MTLSizeMake(HK, n_blks, 1), MTLSizeMake(128, 1, 1));
    st.barrier();

    st.set_pipeline(get_q4_gdn_prefill_nax_pso("oxil_q4_gdn_scan_blk16_nax", false));
    st.set_buffer(mk_te_buf(q_b), 0); st.set_buffer(mk_te_buf(k_b), 1); st.set_buffer(mk_te_buf(v_b), 2);
    st.set_buffer(mk_te_buf(sol_b), 3); st.set_buffer(mk_te_buf(st_nax), 4); st.set_buffer(mk_te_buf(out_nax), 5);
    st.set_buffer(mk_te_buf(st_nax), 6); st.set_buffer(mk_te_buf(st_nax), 7); st.set_bytes(&p, sizeof(p), 8);
    st.dispatch(MTLSizeMake(2u, HV, 1), MTLSizeMake(128, 1, 1));

    st.set_pipeline(get_q4_gdn_prefill_pso("oxil_q4_gdn_scan_blk16_alu", false));
    st.set_buffer(mk_te_buf(q_b), 0); st.set_buffer(mk_te_buf(k_b), 1); st.set_buffer(mk_te_buf(v_b), 2);
    st.set_buffer(mk_te_buf(sol_b), 3); st.set_buffer(mk_te_buf(st_alu), 4); st.set_buffer(mk_te_buf(out_alu), 5);
    st.set_buffer(mk_te_buf(st_alu), 6); st.set_buffer(mk_te_buf(st_alu), 7); st.set_bytes(&p, sizeof(p), 8);
    st.dispatch(MTLSizeMake(4u, HV, 1), MTLSizeMake(128, 1, 1));
    st.commit_and_wait();
    release_test_res(rset);
  } catch (...) {
    st.abort();
    release_test_res(rset);
    throw;
  }

  const auto* onp = static_cast<const std::uint16_t*>(out_nax.contents);
  const auto* oap = static_cast<const std::uint16_t*>(out_alu.contents);
  const auto* snp = static_cast<const float*>(st_nax.contents);
  const auto* sap = static_cast<const float*>(st_alu.contents);
  float max_o = 0.0f, max_s = 0.0f;
  for (std::size_t i = 0u; i < std::size_t(M) * HV * D; ++i) {
    const float a = bf16_to_f32_te(onp[i]), b = bf16_to_f32_te(oap[i]);
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    max_o = std::max(max_o, std::fabs(a - b));
  }
  for (std::size_t i = 0u; i < std::size_t(HV) * D * D; ++i) {
    if (!std::isfinite(snp[i]) || !std::isfinite(sap[i])) return false;
    max_s = std::max(max_s, std::fabs(snp[i] - sap[i]));
  }
  return (max_o < 8e-3f) && (max_s < 5e-3f);
}

bool selftest_q4_prefill_moe_nax(id<MTLDevice> dev) {
  if (!OxilContext::instance().caps().has_metal32_bfloat) return false;
  constexpr std::uint32_t M = 32u, H = 128u, NI = 64u, NE = 8u, TOPK = 2u, GS = 64u;
  struct MoeP { std::uint32_t M, H, NI, NE, TOPK, has_packed_sg, rt_f16, norm_topk_prob, tile_bm, sh_ni, pad0, pad1; };
  RngTe rng{0x5A17E9C4B2D8103FULL};
  id<MTLBuffer> x_b = mk_te_shared(dev, M * H * 2u), rl_b = mk_te_shared(dev, M * (NE + 1u) * 2u);
  id<MTLBuffer> sh_out_b = mk_te_shared(dev, M * H * 2u), sh_g_b = mk_te_shared(dev, M * 2u);
  id<MTLBuffer> tids_b = mk_te_shared(dev, M * TOPK * 4u), tw_b = mk_te_shared(dev, M * TOPK * 4u);
  id<MTLBuffer> td_b = mk_te_shared(dev, (M * TOPK + NE) * 8u), ss_b = mk_te_shared(dev, M * TOPK * 4u), ind_b = mk_te_shared(dev, 64u);
  id<MTLBuffer> act_nax = mk_te_shared(dev, M * TOPK * NI * 2u), act_mma = mk_te_shared(dev, M * TOPK * NI * 2u);
  id<MTLBuffer> sl_nax = mk_te_shared(dev, M * TOPK * H * 2u), sl_mma = mk_te_shared(dev, M * TOPK * H * 2u);
  id<MTLBuffer> out_nax = mk_te_shared(dev, M * H * 2u), out_mma = mk_te_shared(dev, M * H * 2u);
  id<MTLBuffer> gu_w = mk_te_shared(dev, NE * 2u * NI * (H / 2u)), gu_s = mk_te_shared(dev, NE * 2u * NI * (H / GS) * 2u);
  id<MTLBuffer> gu_b = mk_te_shared(dev, NE * 2u * NI * (H / GS) * 2u), dn_w = mk_te_shared(dev, NE * H * (NI / 2u));
  id<MTLBuffer> dn_s = mk_te_shared(dev, NE * H * (NI / GS) * 2u), dn_b = mk_te_shared(dev, NE * H * (NI / GS) * 2u);
  auto* xp = static_cast<std::uint16_t*>(x_b.contents), *rlp = static_cast<std::uint16_t*>(rl_b.contents);
  auto* shop = static_cast<std::uint16_t*>(sh_out_b.contents);
  for (std::size_t i = 0u; i < M * H; ++i) { xp[i] = f32_to_bf16_te(rng.next_f() * 0.5f); shop[i] = f32_to_bf16_te(rng.next_f() * 0.3f); }
  for (std::size_t i = 0u; i < M * (NE + 1u); ++i) rlp[i] = f32_to_bf16_te(rng.next_f() * 1.2f);
  fill_te_q4(rng, gu_w, gu_s, gu_b, NE * 2u * NI, H, GS);
  fill_te_q4(rng, dn_w, dn_s, dn_b, NE * H, NI, GS);

  OxilCommandStream st(true, false);
  if (!st.using_metal4()) return false;
  id<MTLResidencySet> rset = nil;
  try {
    st.begin();
    attach_test_res(dev, st, {x_b, rl_b, sh_out_b, sh_g_b, tids_b, tw_b, td_b, ss_b, ind_b,
                              act_nax, act_mma, sl_nax, sl_mma, out_nax, out_mma,
                              gu_w, gu_s, gu_b, dn_w, dn_s, dn_b}, &rset);
    MoeP mp{M, H, NI, NE, TOPK, 1u, 0u, 1u, 32u, NI, 0u, 0u};
    st.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_route", false, 4u, GS));
    st.set_buffer(mk_te_buf(rl_b), 0); st.set_buffer(mk_te_buf(rl_b), 1); st.set_buffer(mk_te_buf(tids_b), 2);
    st.set_buffer(mk_te_buf(tw_b), 3); st.set_buffer(mk_te_buf(sh_g_b), 4); st.set_bytes(&mp, sizeof(mp), 5);
    st.dispatch(MTLSizeMake(1, (M + 7u) / 8u, 1), MTLSizeMake(256, 1, 1)); st.barrier();

    st.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_bucket", false, 4u, GS));
    st.set_buffer(mk_te_buf(tids_b), 0); st.set_buffer(mk_te_buf(td_b), 1); st.set_buffer(mk_te_buf(ss_b), 2);
    st.set_buffer(mk_te_buf(ind_b), 3); st.set_bytes(&mp, sizeof(mp), 4);
    st.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1)); st.barrier();

    st.set_pipeline(get_q4_moe_prefill_nax_pso("oxil_q4_moe_prefill_gu_nax", false, 4u, GS));
    st.set_buffer(mk_te_buf(x_b), 0); st.set_buffer(mk_te_buf(gu_w), 1); st.set_buffer(mk_te_buf(gu_s), 2);
    st.set_buffer(mk_te_buf(gu_b), 3); st.set_buffer(mk_te_buf(td_b), 4); st.set_buffer(mk_te_buf(ss_b), 5);
    st.set_buffer(mk_te_buf(act_nax), 6); st.set_bytes(&mp, sizeof(mp), 7);
    st.dispatch_indirect(mk_te_buf(ind_b, 0u), MTLSizeMake(128, 1, 1));

    st.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_gu_mma", false, 4u, GS));
    st.set_buffer(mk_te_buf(x_b), 0); st.set_buffer(mk_te_buf(x_b), 1); st.set_buffer(mk_te_buf(gu_w), 2);
    st.set_buffer(mk_te_buf(gu_s), 3); st.set_buffer(mk_te_buf(gu_b), 4); st.set_buffer(mk_te_buf(td_b), 5);
    st.set_buffer(mk_te_buf(ss_b), 6); st.set_buffer(mk_te_buf(act_mma), 7); st.set_bytes(&mp, sizeof(mp), 8);
    st.dispatch_indirect(mk_te_buf(ind_b, 0u), MTLSizeMake(128, 1, 1)); st.barrier();

    st.set_pipeline(get_q4_moe_prefill_nax_pso("oxil_q4_moe_prefill_down_nax", false, 4u, GS));
    st.set_buffer(mk_te_buf(act_nax), 0); st.set_buffer(mk_te_buf(dn_w), 1); st.set_buffer(mk_te_buf(dn_s), 2);
    st.set_buffer(mk_te_buf(dn_b), 3); st.set_buffer(mk_te_buf(td_b), 4); st.set_buffer(mk_te_buf(ss_b), 5);
    st.set_buffer(mk_te_buf(sl_nax), 6); st.set_bytes(&mp, sizeof(mp), 7);
    st.dispatch_indirect(mk_te_buf(ind_b, 16u), MTLSizeMake(128, 1, 1));

    st.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_down_mma", false, 4u, GS));
    st.set_buffer(mk_te_buf(act_mma), 0); st.set_buffer(mk_te_buf(dn_w), 1); st.set_buffer(mk_te_buf(dn_s), 2);
    st.set_buffer(mk_te_buf(dn_b), 3); st.set_buffer(mk_te_buf(td_b), 4); st.set_buffer(mk_te_buf(ss_b), 5);
    st.set_buffer(mk_te_buf(sl_mma), 6); st.set_bytes(&mp, sizeof(mp), 7);
    st.dispatch_indirect(mk_te_buf(ind_b, 16u), MTLSizeMake(128, 1, 1)); st.barrier();

    st.set_pipeline(get_q4_moe_prefill_pso("oxil_q4_moe_prefill_combine", false, 4u, GS));
    st.set_buffer(mk_te_buf(sl_nax), 0); st.set_buffer(mk_te_buf(tw_b), 1); st.set_buffer(mk_te_buf(sh_out_b), 2);
    st.set_buffer(mk_te_buf(sh_g_b), 3); st.set_buffer(mk_te_buf(out_nax), 4); st.set_bytes(&mp, sizeof(mp), 5);
    st.dispatch(MTLSizeMake((H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
    st.set_buffer(mk_te_buf(sl_mma), 0); st.set_buffer(mk_te_buf(out_mma), 4);
    st.dispatch(MTLSizeMake((H + 255u) / 256u, M, 1), MTLSizeMake(256, 1, 1));
    st.commit_and_wait();
    release_test_res(rset);
  } catch (...) {
    st.abort();
    release_test_res(rset);
    throw;
  }

  const auto* onp = static_cast<const std::uint16_t*>(out_nax.contents);
  const auto* omp = static_cast<const std::uint16_t*>(out_mma.contents);
  double err2 = 0.0, ref2 = 0.0;
  for (std::size_t i = 0u; i < std::size_t(M) * H; ++i) {
    const double a = double(bf16_to_f32_te(onp[i])), b = double(bf16_to_f32_te(omp[i]));
    if (!std::isfinite(a) || !std::isfinite(b)) return false;
    err2 += (a - b) * (a - b); ref2 += b * b;
  }
  return std::sqrt(err2 / std::max(ref2, 1e-12)) < 1.5e-2;
}

void run_q4_prefill_nax_selftest_impl() noexcept {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    const auto& caps = ctx.caps();
    if (!caps.has_metal4_nax || !caps.has_metal4_queue || !caps.has_residency_set || q4_prefill_nax_env_disabled()) {
      g_q4_pre_nax_gdn_ok.store(false, std::memory_order_release);
      g_q4_pre_nax_moe_ok.store(false, std::memory_order_release);
      g_q4_pre_nax_done.store(true, std::memory_order_release);
      return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    bool gdn_ok = false, moe_ok = false;
    @try {
      id<MTLDevice> dev = ctx.device();
      try { gdn_ok = selftest_q4_prefill_gdn_nax(dev); } catch (...) { gdn_ok = false; }
      try { moe_ok = selftest_q4_prefill_moe_nax(dev); } catch (...) { moe_ok = false; }
    } @catch (NSException*) {
      gdn_ok = false; moe_ok = false;
    }
    g_q4_pre_nax_gdn_ok.store(gdn_ok, std::memory_order_release);
    g_q4_pre_nax_moe_ok.store(moe_ok, std::memory_order_release);
    if (!gdn_ok || !moe_ok) {
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "[oxil-metal] q4 prefill NAX selftest warning (%.2f ms): gdn=%d moe=%d (falling back to ALU/MMA)\n",
                   ms, int(gdn_ok), int(moe_ok));
    }
    g_q4_pre_nax_done.store(true, std::memory_order_release);
  }
}

}  // namespace

bool oxil_q4_prefill_nax_gdn_ok() noexcept {
  if (q4_prefill_nax_env_disabled()) return false;
  const auto& caps = OxilContext::instance().caps();
  if (!caps.has_metal4_nax || !caps.has_metal4_queue || !caps.has_residency_set) return false;
  if (!g_q4_pre_nax_done.load(std::memory_order_acquire)) std::call_once(g_q4_pre_nax_once, run_q4_prefill_nax_selftest_impl);
  return g_q4_pre_nax_gdn_ok.load(std::memory_order_acquire);
}

bool oxil_q4_prefill_nax_moe_ok() noexcept {
  if (q4_prefill_nax_env_disabled()) return false;
  const auto& caps = OxilContext::instance().caps();
  if (!caps.has_metal4_nax || !caps.has_metal4_queue || !caps.has_residency_set) return false;
  if (!g_q4_pre_nax_done.load(std::memory_order_acquire)) std::call_once(g_q4_pre_nax_once, run_q4_prefill_nax_selftest_impl);
  return g_q4_pre_nax_moe_ok.load(std::memory_order_acquire);
}

void oxil_metal_verify_track_e_prefill() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    const bool prefer_m4 = ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    verify_track_e_nax_compile(dev);
    verify_track_e_gdn_wy(dev, prefer_m4);
    verify_track_e_qsa_pool_quest_attn(dev, prefer_m4);
    verify_track_e_moe_grouped(dev, prefer_m4);
  }
}

}  // namespace oxil::metal
