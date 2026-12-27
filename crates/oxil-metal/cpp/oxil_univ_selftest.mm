#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"
#include "oxil_splash_profile.hpp"

#include "shaders/univ_attn.hpp"
#include "shaders/univ_dflash.hpp"
#include "shaders/univ_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace oxil::metal {

namespace {

bool test_splash_profiles() {
  NSString* path = [NSTemporaryDirectory() stringByAppendingPathComponent:NSUUID.UUID.UUIDString];
  struct Cleanup {
    NSString* file;
    ~Cleanup() { [NSFileManager.defaultManager removeItemAtPath:file error:nil]; }
  } cleanup{path};
  if (load_splash(path)) return false;
  for (const SplashProfile p : {SplashProfile{4096, 4, 3, {}, 1e-6, true},
                               SplashProfile{4096, 4, 3, {}, 0, false},
                               SplashProfile{4096, 4, 3, {}, 0.001, true}}) {
    save_splash(path, p);
    if (!load_splash(path) || load_splash(path, true).has_value() != (p.greedy && p.kl <= 1e-6))
      return false;
  }
  SplashError error;
  error.include(1, 100, 400);
  if (!error.acceptable() || error.ane != 0.10 || error.ffn != 0.05) return false;
  error.include(1, 99, 500);
  error.include(0, 1, 1);
  if (error.acceptable()) return false;
  for (double bad : {0., -1., double(INFINITY), double(NAN)}) {
    SplashError invalid;
    invalid.include(1, bad, 400);
    if (invalid.acceptable()) return false;
  }
  for (const SplashProfile valid : {SplashProfile{4096, 4, 3, {0.10, 0.05}},
                                    SplashProfile{0, 4, 4, {}}}) {
    save_splash(path, valid);
    auto saved = load_splash(path);
    if (!saved || saved->channels != valid.channels || saved->gpu != valid.gpu) return false;
  }
  for (const SplashProfile bad : {SplashProfile{8192, 4, 3, {}}, SplashProfile{4096, 4, 3, {0.101, 0.01}},
                                 SplashProfile{6144, 4, 3, {0.01, 0.051}}, SplashProfile{6144, 4, 5, {}}}) {
    save_splash(path, bad);
    if (load_splash(path)) return false;
  }
  return [@"broken" writeToFile:path atomically:YES encoding:NSUTF8StringEncoding error:nil] &&
         !load_splash(path);
}

inline std::uint16_t f2bf(float f) noexcept {
  std::uint32_t u = 0u; std::memcpy(&u, &f, 4);
  return static_cast<std::uint16_t>((u + 0x7FFFu + ((u >> 16u) & 1u)) >> 16u);
}
inline float bf2f(std::uint16_t h) noexcept {
  std::uint32_t u = static_cast<std::uint32_t>(h) << 16u; float v = 0.0f; std::memcpy(&v, &u, 4);
  return v;
}
inline float next_rf(std::uint64_t& rng) noexcept {
  rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
  return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
}
inline id<MTLBuffer> mk_sh(id<MTLDevice> dev, const void* src, std::size_t n) {
  return src ? [dev newBufferWithBytes:src length:n options:MTLResourceStorageModeShared]
             : [dev newBufferWithLength:n options:MTLResourceStorageModeShared];
}
inline BufRef wrap_all(id<MTLBuffer> b) { return OxilArena::wrap(b, 0, b.length); }

bool test_narrow_vocab_and_multi4(id<MTLDevice> dev, std::uint64_t& rng) {
  constexpr std::uint32_t M = 6u, K = 256u, Nfull = 512u, Npre = 128u, Tst = 448u, Nsub = 192u, GS = 64u, NG = K / GS;
  std::vector<std::uint16_t> x_bf(M * K), s_bf(Nfull * NG), b_bf(Nfull * NG);
  std::vector<std::uint8_t> w_q4(Nfull * (K / 2u));
  for (auto& e : x_bf) e = f2bf(next_rf(rng));
  for (std::size_t i = 0u; i < Nfull * NG; ++i) {
    s_bf[i] = f2bf(0.05f + 0.02f * std::fabs(next_rf(rng)));
    b_bf[i] = f2bf(next_rf(rng) * 0.1f);
  }
  for (auto& e : w_q4) { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; e = std::uint8_t(rng >> 56); }
  for (std::uint32_t g = 0u; g < NG; ++g) { s_bf[470u * NG + g] = f2bf(4.0f); b_bf[470u * NG + g] = f2bf(8.0f); }
  for (std::uint32_t c = 0u; c < K; ++c) x_bf[c] = f2bf(1.0f);

  id<MTLBuffer> bx = mk_sh(dev, x_bf.data(), x_bf.size() * 2u), bw = mk_sh(dev, w_q4.data(), w_q4.size());
  id<MTLBuffer> bs = mk_sh(dev, s_bf.data(), s_bf.size() * 2u), bb = mk_sh(dev, b_bf.data(), b_bf.size() * 2u);
  id<MTLBuffer> by_f = mk_sh(dev, nullptr, M * Nfull * 2u), by_s = mk_sh(dev, nullptr, M * Nsub * 2u);
  id<MTLBuffer> ym0 = mk_sh(dev, nullptr, M * 256u * 2u), ym1 = mk_sh(dev, nullptr, M * 128u * 2u);
  id<MTLBuffer> ym2 = mk_sh(dev, nullptr, M * 128u * 2u), ym3 = mk_sh(dev, nullptr, M * 256u * 2u);
  OxilArena arena(dev, 8ULL << 20, 4096ULL);
  OxilCommandStream st(false, false);
  const BufRef rx = wrap_all(bx), rw = wrap_all(bw), rs = wrap_all(bs), rb = wrap_all(bb);
  st.begin();
  encode_qgemm_auto(st, arena, rx, rw, rs, rb, wrap_all(by_f), M, Nfull, K, 4u, GS);
  encode_qgemm_auto(st, arena, rx, rw, rs, rb, wrap_all(by_s), M, Nsub, K, 4u, GS, Npre, Tst);
  encode_lm_head_argmax(st, arena, rx, rw, rs, rb, M, Nsub, K, 4u, GS, arena.shared_ref(0, M * 4u), 0u, nullptr, nullptr, nullptr, Npre, Tst);
  QgemmMulti4Target t4[4] = {{rw, rs, rb, wrap_all(ym0), 256u}, {rw, rs, rb, wrap_all(ym1), 128u},
                             {rw, rs, rb, wrap_all(ym2), 128u}, {rw, rs, rb, wrap_all(ym3), 256u}};
  if (!encode_qgemm_multi4(st, arena, rx, t4, M, K, 4u, GS)) return false;
  st.commit_and_wait();

  const auto* yf = static_cast<const std::uint16_t*>(by_f.contents);
  const auto* ys = static_cast<const std::uint16_t*>(by_s.contents);
  const auto* p0 = static_cast<const std::uint16_t*>(ym0.contents);
  const auto* p1 = static_cast<const std::uint16_t*>(ym1.contents);
  if (static_cast<const std::uint32_t*>(arena.shared_ptr(0))[0] != 470u) return false;
  for (std::uint32_t m = 0u; m < M; ++m) {
    for (std::uint32_t r = 0u; r < Nsub; ++r) {
      const std::uint32_t sr = (r < Npre) ? r : (Tst + (r - Npre));
      if (std::fabs(bf2f(ys[m * Nsub + r]) - bf2f(yf[m * Nfull + sr])) > 0.02f) return false;
    }
    for (std::uint32_t r = 0u; r < 256u; ++r)
      if (std::fabs(bf2f(p0[m * 256u + r]) - bf2f(yf[m * Nfull + r])) > 0.02f ||
          (r < 128u && std::fabs(bf2f(p1[m * 128u + r]) - bf2f(yf[m * Nfull + r])) > 0.02f)) return false;
  }
  return true;
}

bool test_tree_kv_commit_and_accept(
    id<MTLDevice> dev, id<MTLComputePipelineState> pso_qk, id<MTLComputePipelineState> pso_kvc,
    id<MTLComputePipelineState> pso_as, id<MTLComputePipelineState> pso_am,
    id<MTLComputePipelineState> pso_acc, std::uint64_t& rng) {
  constexpr std::uint32_t NQ = 8u, NKV = 2u, D = 128u, Cap = 64u, Pos = 32u, M = 6u;
  const std::int8_t parents[M] = {-1, 0, 1, 0, 3, 1};
  std::uint32_t dp[2] = {}, tm[8] = {};
  if (!pack_univ_tree(parents, M, dp, tm)) return false;

  const std::size_t hb2 = univ_kv_head_bytes(D, 2u);
  std::vector<std::uint16_t> q_in(M * NQ * D), k_in(M * NKV * D), v_in(M * NKV * D);
  for (auto& e : q_in) e = f2bf(next_rf(rng));
  for (auto& e : k_in) e = f2bf(1.2f + next_rf(rng));
  for (auto& e : v_in) e = f2bf(-0.8f + next_rf(rng));
  std::vector<std::uint16_t> q_l(3u * NQ * D), k_l(3u * NKV * D), v_l(3u * NKV * D);
  const std::uint32_t path[3] = {0u, 3u, 4u};
  for (std::uint32_t i = 0u; i < 3u; ++i) {
    std::memcpy(q_l.data() + i * NQ * D, q_in.data() + path[i] * NQ * D, NQ * D * 2u);
    std::memcpy(k_l.data() + i * NKV * D, k_in.data() + path[i] * NKV * D, NKV * D * 2u);
    std::memcpy(v_l.data() + i * NKV * D, v_in.data() + path[i] * NKV * D, NKV * D * 2u);
  }
  id<MTLBuffer> bq_t = mk_sh(dev, q_in.data(), q_in.size() * 2u), bk_i = mk_sh(dev, k_in.data(), k_in.size() * 2u);
  id<MTLBuffer> bv_i = mk_sh(dev, v_in.data(), v_in.size() * 2u), bq_l = mk_sh(dev, q_l.data(), q_l.size() * 2u);
  id<MTLBuffer> bk_l = mk_sh(dev, k_l.data(), k_l.size() * 2u), bv_l = mk_sh(dev, v_l.data(), v_l.size() * 2u);
  id<MTLBuffer> bkc_t = mk_sh(dev, nullptr, NKV * Cap * hb2), bvc_t = mk_sh(dev, nullptr, NKV * Cap * hb2);
  id<MTLBuffer> bkc_l = mk_sh(dev, nullptr, NKV * Cap * hb2), bvc_l = mk_sh(dev, nullptr, NKV * Cap * hb2);
  std::memset(bkc_t.contents, 0, bkc_t.length); std::memset(bvc_t.contents, 0, bvc_t.length);
  std::memset(bkc_l.contents, 0, bkc_l.length); std::memset(bvc_l.contents, 0, bvc_l.length);
  id<MTLBuffer> bo_ts = mk_sh(dev, nullptr, M * NQ * D * 2u), bo_tm = mk_sh(dev, nullptr, M * NQ * D * 2u);
  id<MTLBuffer> bo_l = mk_sh(dev, nullptr, 3u * NQ * D * 2u);

  const float nls = static_cast<float>(-2.0 * std::log2(500000.0) / double(D));
  OxilCommandStream st(false, false);
  st.begin();
  auto run_qk = [&](id<MTLBuffer> q, id<MTLBuffer> k, id<MTLBuffer> v, id<MTLBuffer> kc, id<MTLBuffer> vc, std::uint32_t m, bool ta) {
    UnivQkPrepParamsHost qp{m, NQ, NKV, D, Pos, Cap, 0u, 1u, nls, 1e-5f, 1.0f, 1u, 0u, 2u, 0u, 0u, 0u, ta ? 1u : 0u, {ta ? dp[0] : 0u, ta ? dp[1] : 0u}};
    st.set_pipeline(pso_qk);
    st.set_buffer(wrap_all(q), 0); st.set_buffer(wrap_all(k), 1); st.set_buffer(wrap_all(v), 2);
    st.set_buffer(wrap_all(q), 3); st.set_buffer(wrap_all(k), 4); st.set_buffer(wrap_all(kc), 5);
    st.set_buffer(wrap_all(vc), 6); st.set_bytes(&qp, sizeof(qp), 7); st.set_buffer(wrap_all(q), 8);
    st.dispatch(MTLSizeMake(1, NQ + 2u * NKV, m), MTLSizeMake(32, 1, 1));
  };
  run_qk(bq_t, bk_i, bv_i, bkc_t, bvc_t, M, true);
  run_qk(bq_l, bk_l, bv_l, bkc_l, bvc_l, 3u, false);
  st.barrier();

  UnivAttnParamsHost apt{};
  apt.M = M; apt.n_q = NQ; apt.n_kv = NKV; apt.head_dim = D; apt.pos_base = Pos; apt.kv_cap = Cap;
  apt.kv_mode = 2u; apt.num_splits = 1u; apt.attn_scale = 1.0f / std::sqrt(float(D));
  apt.tree_active = 1u; apt.depth_packed[0] = dp[0]; apt.depth_packed[1] = dp[1];
  for (int i = 0; i < 8; ++i) apt.tree_mask_packed[i] = tm[i];
  auto disp_a = [&](id<MTLComputePipelineState> pso, MTLSize g, id<MTLBuffer> q, id<MTLBuffer> kc, id<MTLBuffer> vc, id<MTLBuffer> dst, const UnivAttnParamsHost& ap) {
    st.set_pipeline(pso);
    st.set_buffer(wrap_all(q), 0); st.set_buffer(wrap_all(kc), 1); st.set_buffer(wrap_all(vc), 2);
    st.set_buffer(wrap_all(dst), 3); st.set_buffer(wrap_all(dst), 4); st.set_buffer(wrap_all(dst), 5);
    st.set_buffer(wrap_all(dst), 6); st.set_bytes(&ap, sizeof(ap), 7); st.set_buffer(wrap_all(dst), 8);
    st.dispatch(g, MTLSizeMake(128, 1, 1));
  };
  disp_a(pso_as, MTLSizeMake(1, NQ, M), bq_t, bkc_t, bvc_t, bo_ts, apt);
  disp_a(pso_am, MTLSizeMake(1, (M * (NQ / NKV) + 15u) / 16u, NKV), bq_t, bkc_t, bvc_t, bo_tm, apt);
  UnivAttnParamsHost apl = apt; apl.M = 3u; apl.tree_active = 0u;
  disp_a(pso_as, MTLSizeMake(1, NQ, 3u), bq_l, bkc_l, bvc_l, bo_l, apl);
  st.barrier();

  UnivKvPathCommitParams kcp{NKV, D, Cap, Pos, 0u, 2u, 3u, 0u, {0u, 3u, 4u}};
  st.set_pipeline(pso_kvc);
  st.set_buffer(wrap_all(bkc_t), 0); st.set_buffer(wrap_all(bvc_t), 1); st.set_bytes(&kcp, sizeof(kcp), 2);
  st.dispatch(MTLSizeMake(1, NKV, 1), MTLSizeMake(256, 1, 1));

  const std::uint32_t t_toks[6] = {10u, 20u, 30u, 40u, 50u, 60u}, t_am[6] = {40u, 30u, 77u, 50u, 99u, 88u};
  const std::int32_t t_par[6] = {-1, 0, 1, 0, 3, 1};
  id<MTLBuffer> bt_tok = mk_sh(dev, t_toks, sizeof(t_toks)), bt_par = mk_sh(dev, t_par, sizeof(t_par));
  id<MTLBuffer> bt_am = mk_sh(dev, t_am, sizeof(t_am)), bt_res = mk_sh(dev, nullptr, 256u);
  UnivAcceptParamsHost acp{6u, 10u, 1u, 0u, {99u, 0u, 0u, 0u}};
  st.set_pipeline(pso_acc);
  st.set_buffer(wrap_all(bt_tok), 0); st.set_buffer(wrap_all(bt_par), 1); st.set_buffer(wrap_all(bt_am), 2);
  st.set_buffer(wrap_all(bt_res), 3); st.set_bytes(&acp, sizeof(acp), 4);
  st.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
  st.commit_and_wait();

  const auto* ts = static_cast<const std::uint16_t*>(bo_ts.contents);
  const auto* tm_p = static_cast<const std::uint16_t*>(bo_tm.contents);
  const auto* lp = static_cast<const std::uint16_t*>(bo_l.contents);
  for (std::uint32_t i = 0u; i < 3u; ++i)
    for (std::uint32_t c = 0u; c < NQ * D; ++c) {
      const float ref = bf2f(lp[i * NQ * D + c]);
      if (std::fabs(ref - bf2f(ts[path[i] * NQ * D + c])) > 0.015f ||
          std::fabs(ref - bf2f(tm_p[path[i] * NQ * D + c])) > 0.015f) return false;
    }
  for (std::uint32_t h = 0u; h < NKV; ++h) {
    const std::size_t off = (std::size_t(h) * Cap + Pos) * hb2;
    if (std::memcmp(static_cast<const char*>(bkc_t.contents) + off, static_cast<const char*>(bkc_l.contents) + off, 3u * hb2) != 0 ||
        std::memcmp(static_cast<const char*>(bvc_t.contents) + off, static_cast<const char*>(bvc_l.contents) + off, 3u * hb2) != 0) return false;
  }
  const auto* ar = static_cast<const UnivAcceptResultHost*>(bt_res.contents);
  return ar->keep == 3u && ar->accepted == 2u && ar->next_anchor_id == 99u && ar->hit_eos == 1u &&
         ar->commit_idx[0] == 0u && ar->commit_idx[1] == 3u && ar->commit_idx[2] == 4u;
}

bool test_indirect_batch_splits(
    id<MTLDevice> dev, id<MTLComputePipelineState> pso_plan, id<MTLComputePipelineState> pso_ind,
    id<MTLComputePipelineState> pso_red, id<MTLComputePipelineState> pso_ref, std::uint64_t& rng) {
  constexpr std::uint32_t B = 3u, NQ = 16u, NKV = 2u, D = 128u;
  const std::uint32_t lens[B] = {64u, 600u, 1100u}, caps[B] = {128u, 640u, 1152u};
  const std::size_t hb2 = univ_kv_head_bytes(D, 2u);
  std::vector<std::uint16_t> q_h(B * NQ * D), ag_h(B * NQ * D);
  for (auto& e : q_h) e = f2bf(next_rf(rng));
  for (auto& e : ag_h) e = f2bf(next_rf(rng) * 2.0f);
  id<MTLBuffer> bq = mk_sh(dev, q_h.data(), q_h.size() * 2u), bag = mk_sh(dev, ag_h.data(), ag_h.size() * 2u);
  id<MTLBuffer> bo_ind = mk_sh(dev, nullptr, q_h.size() * 2u), bo_ref = mk_sh(dev, nullptr, q_h.size() * 2u);
  id<MTLBuffer> bpo = mk_sh(dev, nullptr, 128u * NQ * D * 4u), bpm = mk_sh(dev, nullptr, 128u * NQ * 4u);
  id<MTLBuffer> bpl = mk_sh(dev, nullptr, 128u * NQ * 4u), bplan = mk_sh(dev, nullptr, sizeof(OxilAttnSplitsPlan));
  std::vector<id<MTLBuffer>> k_bufs(B), v_bufs(B), all_kv;
  OxilAttnLaneDesc lds[B] = {};
  for (std::uint32_t r = 0u; r < B; ++r) {
    std::vector<std::uint8_t> kd(NKV * caps[r] * hb2), vd(NKV * caps[r] * hb2);
    for (std::size_t i = 0u; i < NKV * caps[r]; ++i) {
      for (std::uint32_t j = 0u; j < 64u; ++j) { kd[i * hb2 + j] = std::uint8_t((i * 7u + j) & 0xFFu); vd[i * hb2 + j] = std::uint8_t((i * 11u + j * 3u) & 0xFFu); }
      const std::uint16_t sp[2] = {0x2C00u, 0xC800u};
      for (std::uint32_t b = 0u; b < 4u; ++b) {
        std::memcpy(kd.data() + i * hb2 + 64u + b * 4u, sp, 4u);
        std::memcpy(vd.data() + i * hb2 + 64u + b * 4u, sp, 4u);
      }
    }
    k_bufs[r] = mk_sh(dev, kd.data(), kd.size()); v_bufs[r] = mk_sh(dev, vd.data(), vd.size());
    all_kv.push_back(k_bufs[r]); all_kv.push_back(v_bufs[r]);
    lds[r] = {k_bufs[r].gpuAddress, v_bufs[r].gpuAddress, r, lens[r], caps[r], 0u, 0u, 2u, 0u, 0u};
  }
  id<MTLBuffer> blanes = mk_sh(dev, lds, sizeof(lds));
  OxilAttnSplitCost cost{B, NQ, NKV, D, 16u, 4u, 128u, 32u, 256u, 1u, 1.0f / std::sqrt(float(D)), 128.0f};
  OxilCommandStream st(false, false); st.begin();
  st.set_pipeline(pso_plan); st.set_buffer(wrap_all(blanes), 0); st.set_buffer(wrap_all(bplan), 1);
  st.set_bytes(&cost, sizeof(cost), 2); st.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(64, 1, 1)); st.barrier();
  st.use_resources(all_kv, MTLResourceUsageRead);
  st.set_pipeline(pso_ind);
  st.set_buffer(wrap_all(bq), 0); st.set_buffer(wrap_all(bo_ind), 1); st.set_buffer(wrap_all(bpo), 2);
  st.set_buffer(wrap_all(bpm), 3); st.set_buffer(wrap_all(bpl), 4); st.set_buffer(wrap_all(blanes), 5);
  st.set_buffer(wrap_all(bplan), 6); st.set_buffer(wrap_all(bag), 7);
  st.dispatch_indirect(OxilArena::wrap(bplan, 0, 16u), MTLSizeMake(128, 1, 1)); st.barrier();
  st.set_pipeline(pso_red);
  st.set_buffer(wrap_all(bpo), 0); st.set_buffer(wrap_all(bpm), 1); st.set_buffer(wrap_all(bpl), 2);
  st.set_buffer(wrap_all(bo_ind), 3); st.set_buffer(wrap_all(blanes), 4); st.set_buffer(wrap_all(bplan), 5);
  st.set_buffer(wrap_all(bag), 6);
  st.dispatch_indirect(OxilArena::wrap(bplan, 16u, 16u), MTLSizeMake(128, 1, 1)); st.barrier();
  for (std::uint32_t r = 0u; r < B; ++r) {
    UnivAttnParamsHost ap{};
    ap.M = 1u; ap.n_q = NQ; ap.n_kv = NKV; ap.head_dim = D; ap.pos_base = lens[r] - 1u;
    ap.kv_cap = caps[r]; ap.kv_mode = 2u; ap.num_splits = 1u; ap.attn_scale = cost.attn_scale; ap.has_attn_gate = 1u;
    const std::uint64_t rb = std::uint64_t(NQ) * D * 2ULL;
    st.set_pipeline(pso_ref);
    st.set_buffer(OxilArena::wrap(bq, r * rb, rb), 0); st.set_buffer(wrap_all(k_bufs[r]), 1);
    st.set_buffer(wrap_all(v_bufs[r]), 2); st.set_buffer(OxilArena::wrap(bo_ref, r * rb, rb), 3);
    st.set_buffer(wrap_all(bpo), 4); st.set_buffer(wrap_all(bpm), 5); st.set_buffer(wrap_all(bpl), 6);
    st.set_bytes(&ap, sizeof(ap), 7); st.set_buffer(OxilArena::wrap(bag, r * rb, rb), 8);
    st.dispatch(MTLSizeMake(1, NQ, 1), MTLSizeMake(128, 1, 1));
  }
  st.commit_and_wait();
  const auto* pi = static_cast<const std::uint16_t*>(bo_ind.contents);
  const auto* pr = static_cast<const std::uint16_t*>(bo_ref.contents);
  for (std::size_t i = 0u; i < q_h.size(); ++i) if (std::fabs(bf2f(pi[i]) - bf2f(pr[i])) > 0.02f) return false;
  return true;
}

}  // namespace

bool oxil_metal_univ_selftest() {
  @autoreleasepool {
    if (!test_splash_profiles()) return false;
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    if (!dev) return false;
    const bool bf16_hw = ctx.caps().has_metal32_bfloat;
    const std::uint32_t lv = bf16_hw ? 32u : 31u;
    const std::string tag = bf16_hw ? "_bf16" : "_swbf16";
    const std::string ops_src = build_univ_ops_source(bf16_hw);
    const std::string attn_src = build_univ_attn_source(bf16_hw);
    const std::string df_src = build_univ_dflash_source(bf16_hw);
    auto gp = [&](const std::string& k, const std::string& s, const char* fn) {
      return ctx.get_pipeline(k + tag, s.c_str(), fn, lv);
    };
    auto pso_qk = gp("univ_st_qk_v3", ops_src, "univ_qk_prep_and_kv_write"), pso_gate = gp("univ_st_gate_v2", ops_src, "univ_gated_elem");
    auto pso_kvc = gp("univ_st_kvc_v1", ops_src, "univ_kv_path_commit"), pso_as = gp("univ_st_as_v3", attn_src, "univ_flash_attn_split");
    auto pso_ag = gp("univ_st_ag_v9", attn_src, "univ_flash_attn_gqa_m1"), pso_am = gp("univ_st_am_v5", attn_src, "univ_flash_attn_mma");
    auto pso_apf = gp("univ_st_apf_v5", attn_src, "univ_flash_attn_prefill_bq64"), pso_apf32 = gp("univ_st_apf32_v3", attn_src, "univ_flash_attn_prefill_bq32");
    auto pso_ar = gp("univ_st_ar_v4", attn_src, "univ_flash_attn_reduce"), pso_plan = gp("univ_st_plan_v1", attn_src, "oxil_attn_plan_splits");
    auto pso_ind = gp("univ_st_ind_v1", attn_src, "univ_flash_attn_gqa_m1_indirect"), pso_ired = gp("univ_st_ired_v1", attn_src, "oxil_attn_reduce_indirect");
    auto pso_acc = gp("univ_st_acc_v1", df_src, "univ_accept_tree_greedy");
    if (!pso_qk || !pso_gate || !pso_kvc || !pso_as || !pso_ag || !pso_am || !pso_apf ||
        !pso_apf32 || !pso_ar || !pso_plan || !pso_ind || !pso_ired || !pso_acc ||
        !gp("univ_st_kvc_ind_v1", ops_src, "univ_kv_path_commit_indirect") ||
        !gp("univ_st_df_prep_v1", df_src, "univ_df_ahead_prep") || !gp("univ_st_df_gt_v1", df_src, "univ_df_gather_taps") ||
        !gp("univ_st_df_gti_v1", df_src, "univ_df_gather_taps_indirect") || !gp("univ_st_df_sci_v1", df_src, "univ_df_ctx_kv_scatter_indirect") ||
        !gp("univ_st_df_embi_v1", df_src, "univ_df_embed_indirect") || !gp("univ_st_df_qki_v1", df_src, "univ_df_qk_prep_indirect") ||
        !gp("univ_st_df_ai_v1", df_src, "univ_df_ring_attn_mma_indirect")) return false;

    std::uint64_t rng = 0x123456789ABCDEFULL;
    constexpr std::uint32_t aM = 8u, aNQ = 16u, aNKV = 2u, aD = 128u, aCap = 144u, aPos = 128u, aGqa = aNQ / aNKV;
    std::vector<std::uint16_t> q_h(aM * aNQ * aD), ag_h(aM * aNQ * aD), k_h(aNKV * aCap * aD), v_h(aNKV * aCap * aD);
    for (auto& e : q_h) e = f2bf(next_rf(rng));
    for (auto& e : ag_h) e = f2bf(next_rf(rng) * 2.0f);
    for (std::uint32_t i = 0u; i < aNKV * aCap * aD; ++i) {
      k_h[i] = f2bf(next_rf(rng) + ((i % aD == 0u) ? 0.05f * float((i / aD) % aCap) : 0.0f));
      v_h[i] = f2bf(next_rf(rng));
    }
    const std::size_t q_bytes = q_h.size() * 2u;
    id<MTLBuffer> bq = mk_sh(dev, q_h.data(), q_bytes), bag = mk_sh(dev, ag_h.data(), q_bytes);
    id<MTLBuffer> bk = mk_sh(dev, k_h.data(), k_h.size() * 2u), bv = mk_sh(dev, v_h.data(), v_h.size() * 2u);
    id<MTLBuffer> bo_r = mk_sh(dev, nullptr, q_bytes), bo_m = mk_sh(dev, nullptr, q_bytes), bo_g = mk_sh(dev, nullptr, q_bytes);
    id<MTLBuffer> bo_p = mk_sh(dev, nullptr, q_bytes), bo_u = mk_sh(dev, nullptr, q_bytes);
    id<MTLBuffer> bpo = mk_sh(dev, nullptr, aM * aNQ * 2u * aD * 4u), bpm = mk_sh(dev, nullptr, aM * aNQ * 8u), bpl = mk_sh(dev, nullptr, aM * aNQ * 8u);
    const bool run_bq64 = (pso_apf.maxTotalThreadsPerThreadgroup >= 512u);
    for (std::uint32_t sp : {1u, 2u}) {
      UnivAttnParamsHost ap{};
      ap.M = aM; ap.n_q = aNQ; ap.n_kv = aNKV; ap.head_dim = aD; ap.pos_base = aPos; ap.kv_cap = aCap;
      ap.kv_mode = 0u; ap.num_splits = sp; ap.attn_scale = 1.0f / std::sqrt(float(aD)); ap.has_attn_gate = 1u;
      auto run_a = [&](id<MTLComputePipelineState> pso, MTLSize g, id<MTLBuffer> dst, std::uint32_t tgsz, std::uint32_t hg) {
        UnivAttnParamsHost cur = ap; cur.has_attn_gate = hg;
        OxilCommandStream st(false, false); st.begin(); st.set_pipeline(pso);
        st.set_buffer(wrap_all(bq), 0); st.set_buffer(wrap_all(bk), 1); st.set_buffer(wrap_all(bv), 2);
        st.set_buffer(wrap_all(dst), 3); st.set_buffer(wrap_all(bpo), 4); st.set_buffer(wrap_all(bpm), 5);
        st.set_buffer(wrap_all(bpl), 6); st.set_bytes(&cur, sizeof(cur), 7); st.set_buffer(wrap_all(bag), 8);
        st.dispatch(g, MTLSizeMake(tgsz, 1, 1));
        if (sp > 1u) {
          st.barrier(); st.set_pipeline(pso_ar);
          st.set_buffer(wrap_all(bpo), 0); st.set_buffer(wrap_all(bpm), 1); st.set_buffer(wrap_all(bpl), 2);
          st.set_buffer(wrap_all(dst), 3); st.set_bytes(&cur, sizeof(cur), 4); st.set_buffer(wrap_all(bag), 5);
          st.dispatch(MTLSizeMake(1, aNQ, aM), MTLSizeMake(128, 1, 1));
        }
        if (hg == 0u) {
          st.barrier(); struct { std::uint32_t rows, cols, mode, ep; } egp{aM, aNQ * aD, 0u, 0u};
          st.set_pipeline(pso_gate);
          st.set_buffer(wrap_all(dst), 0); st.set_buffer(wrap_all(bag), 1); st.set_buffer(wrap_all(dst), 2);
          st.set_buffer(wrap_all(dst), 3); st.set_buffer(wrap_all(dst), 4); st.set_bytes(&egp, sizeof(egp), 5);
          st.dispatch(MTLSizeMake((aNQ * aD + 255u) / 256u, aM, 1), MTLSizeMake(256, 1, 1));
        }
        st.commit_and_wait();
      };
      run_a(pso_as, MTLSizeMake(sp, aNQ, aM), bo_r, 128u, 1u);
      run_a(pso_am, MTLSizeMake(sp, (aM * aGqa + 15u) / 16u, aNKV), bo_m, 128u, 1u);
      run_a(pso_am, MTLSizeMake(sp, (aM * aGqa + 15u) / 16u, aNKV), bo_u, 128u, 0u);
      run_a(pso_ag, MTLSizeMake(sp, ((aGqa + 3u) / 4u) * aNKV, aM), bo_g, 128u, 1u);
      run_a(run_bq64 ? pso_apf : pso_apf32, MTLSizeMake(sp, (aM * aGqa + (run_bq64 ? 63u : 31u)) / (run_bq64 ? 64u : 32u), aNKV), bo_p, run_bq64 ? 512u : 256u, 1u);
      if (std::memcmp(bo_m.contents, bo_u.contents, bo_m.length) != 0) return false;
      const auto* rp = static_cast<const std::uint16_t*>(bo_r.contents), *mp = static_cast<const std::uint16_t*>(bo_m.contents);
      const auto* gp_p = static_cast<const std::uint16_t*>(bo_g.contents), *pp = static_cast<const std::uint16_t*>(bo_p.contents);
      for (std::size_t i = 0u; i < q_h.size(); ++i) {
        const float rv = bf2f(rp[i]);
        if (std::fabs(rv - bf2f(mp[i])) > 0.015f || std::fabs(rv - bf2f(gp_p[i])) > 0.015f || std::fabs(rv - bf2f(pp[i])) > 0.015f) return false;
      }
    }
    return test_narrow_vocab_and_multi4(dev, rng) &&
           test_tree_kv_commit_and_accept(dev, pso_qk, pso_kvc, pso_as, pso_am, pso_acc, rng) &&
           test_indirect_batch_splits(dev, pso_plan, pso_ind, pso_ired, pso_as, rng);
  }
}

}  // namespace oxil::metal
