#import "oxil_qwen4.hpp"
#import "oxil_context.hpp"
#import "shaders/qwen4_qsa_attn.hpp"
#import "shaders/qwen4_qsa_select.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace oxil::metal {

namespace {

inline std::uint16_t f32_to_bf16_q(float v) noexcept {
  if (std::isnan(v)) return 0x7FC0u;
  std::uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  u += 0x7FFFu + ((u >> 16u) & 1u);
  return static_cast<std::uint16_t>(u >> 16u);
}
inline float bf16_to_f32_q(std::uint16_t h) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(h) << 16u;
  float v = 0.0f;
  std::memcpy(&v, &u, 4);
  return v;
}
inline float q4_tq4_sign_cpu(std::uint32_t idx) noexcept {
  std::uint32_t h = idx * 0x9E3779B9u + 0x7F4A7C15u;
  h ^= h >> 16u;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13u;
  return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}
inline void fwht64_cpu(float* x) noexcept {
  for (int len = 1; len < 64; len <<= 1) {
    for (int i = 0; i < 64; i += len * 2) {
      for (int j = 0; j < len; ++j) {
        const float a = x[i + j], b = x[i + j + len];
        x[i + j] = a + b;
        x[i + j + len] = a - b;
      }
    }
  }
  for (int i = 0; i < 64; ++i) x[i] *= 0.125f;
}

struct QsaRng {
  std::uint64_t s = 0x51A79B23C01E8811ULL;
  float next_f() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (static_cast<float>((s >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
  }
  std::uint8_t next_u8() noexcept {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<std::uint8_t>(s >> 56);
  }
};

struct QsaBump {
  std::uint64_t cur = 0;
  std::uint64_t alloc(std::uint64_t n) noexcept {
    const std::uint64_t o = cur;
    cur = (cur + n + 255ULL) & ~255ULL;
    return o;
  }
};

struct Q4QsaAttnP {
  std::uint32_t L, NQ, NKV, D, kv_cap;
  std::int32_t past_len;
  std::uint32_t is_tree;
  std::int32_t compress, k_sel, has_sparse, splits;
  float scale;
  std::uint32_t is_tq4, fused_w, pad0, pad1;
  std::uint32_t ancestor_mask_packed[8];
};

struct Q4QsaSelP {
  std::uint32_t L, n_blk, past_len, compress, k_sel, h_idx, d_idx, np, vp, pb, kp;
  float inv_sqrt_d;
};

void verify_qsa_score_blocks_mma_parity(id<MTLDevice> dev) {
  constexpr std::uint32_t N_BLK = 73u, H_IDX = 4u, D_IDX = 128u;
  for (std::uint32_t L : {3u, 8u, 12u, 16u}) {
    OxilArena arena(dev, 64ULL << 10, 4ULL << 20);
    OxilCommandStream stream(false, /*attach_weights=*/false);
    QsaBump shb;
    const std::uint64_t b_q = std::uint64_t(H_IDX) * L * D_IDX * 2u;
    const std::uint64_t b_k = std::uint64_t(N_BLK) * D_IDX * 2u;
    const std::uint64_t b_s = std::uint64_t(L) * N_BLK * 4u;
    const auto o_q = shb.alloc(b_q), o_k = shb.alloc(b_k);
    const auto o_s_ref = shb.alloc(b_s), o_s_mma = shb.alloc(b_s);
    QsaRng rng;
    auto* qp = static_cast<std::uint16_t*>(arena.shared_ptr(o_q));
    auto* kp = static_cast<std::uint16_t*>(arena.shared_ptr(o_k));
    for (std::size_t i = 0; i < b_q / 2u; ++i) qp[i] = f32_to_bf16_q(rng.next_f() * 1.5f);
    for (std::size_t i = 0; i < b_k / 2u; ++i) kp[i] = f32_to_bf16_q(rng.next_f() * 1.5f);
    const std::uint32_t past_len = 280u;
    const float inv_sd = 1.0f / std::sqrt(float(D_IDX));
    Q4QsaSelP sp{L, N_BLK, past_len, 4u, 16u, H_IDX, D_IDX, 0u, 0u, 1u, 0u, inv_sd};
    stream.begin();
    stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks", false));
    stream.set_buffer(arena.shared_ref(o_q, b_q), 0);
    stream.set_buffer(arena.shared_ref(o_k, b_k), 1);
    stream.set_buffer(arena.shared_ref(o_s_ref, b_s), 2);
    stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake((N_BLK + 15u) / 16u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.set_pipeline(get_q4_qsa_select_pso("oxil_q4_qsa_score_blocks_mma", false));
    stream.set_buffer(arena.shared_ref(o_q, b_q), 0);
    stream.set_buffer(arena.shared_ref(o_k, b_k), 1);
    stream.set_buffer(arena.shared_ref(o_s_mma, b_s), 2);
    stream.set_bytes(&sp, sizeof(sp), 3);
    stream.dispatch(MTLSizeMake((N_BLK + 31u) / 32u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
    stream.commit_and_wait();

    const auto* ref = static_cast<const float*>(arena.shared_ptr(o_s_ref));
    const auto* mma = static_cast<const float*>(arena.shared_ptr(o_s_mma));
    float max_d = 0.0f;
    for (std::size_t i = 0; i < std::size_t(L) * N_BLK; ++i) {
      max_d = std::max(max_d, std::fabs(ref[i] - mma[i]));
    }
    if (max_d > 5e-2f) {
      throw std::runtime_error(
          "QSA score_blocks_mma mismatch L=" + std::to_string(L) + " max_d=" + std::to_string(max_d));
    }
  }
}

void verify_qsa_dense_gqa8_mma_parity(id<MTLDevice> dev) {
  constexpr std::uint32_t NQ = 16u, NKV = 2u, D = 256u, KV_CAP = 512u, PAST = 262u;
  for (std::uint32_t L : {1u, 8u}) {
    for (std::int32_t splits : {1, 8}) {
      for (int sparse : {0, 1}) {
        OxilArena arena(dev, 64ULL << 10, 16ULL << 20);
        OxilCommandStream stream(false, /*attach_weights=*/false);
        QsaBump shb;
        const std::uint64_t b_q = std::uint64_t(NQ) * L * D * 2u;
        const std::uint64_t b_kv = std::uint64_t(NKV) * KV_CAP * D * 2u;
        const std::uint64_t b_top = std::uint64_t(L) * 32u * 4u;
        const std::uint64_t b_po = std::uint64_t(NQ) * L * std::uint64_t(splits) * D * 4u;
        const std::uint64_t b_pm = std::uint64_t(NQ) * L * std::uint64_t(splits) * 4u;
        const auto o_q = shb.alloc(b_q), o_k = shb.alloc(b_kv), o_v = shb.alloc(b_kv);
        const auto o_top = shb.alloc(b_top);
        const auto o_o_ref = shb.alloc(b_q), o_o_mma = shb.alloc(b_q);
        const auto o_po = shb.alloc(b_po), o_pm = shb.alloc(b_pm), o_pl = shb.alloc(b_pm);
        QsaRng rng;
        auto fill = [&](std::uint64_t off, std::size_t n, float sc) {
          auto* p = static_cast<std::uint16_t*>(arena.shared_ptr(off));
          for (std::size_t i = 0; i < n; ++i) p[i] = f32_to_bf16_q(rng.next_f() * sc);
        };
        fill(o_q, b_q / 2u, 2.0f);
        fill(o_k, b_kv / 2u, 2.0f);
        fill(o_v, b_kv / 2u, 5.0f);
        auto* tb = static_cast<std::int32_t*>(arena.shared_ptr(o_top));
        for (std::uint32_t q = 0; q < L; ++q) {
          for (std::uint32_t i = 0; i < 32u; ++i) tb[q * 32u + i] = static_cast<std::int32_t>(i * 2u);
        }
        Q4QsaAttnP ap{L, NQ, NKV, D, KV_CAP, static_cast<std::int32_t>(PAST), 0u, 4, 32, sparse, splits,
                      1.0f / std::sqrt(float(D)), 0u, 0u, 0u, 0u, {}};
        auto run_one = [&](const char* fn, std::uint32_t gy, std::uint32_t tg, std::uint64_t o_out) {
          stream.begin();
          stream.set_pipeline(get_q4_qsa_attn_pso(fn, false));
          stream.set_buffer(arena.shared_ref(o_q, b_q), 0);
          stream.set_buffer(arena.shared_ref(o_k, b_kv), 1);
          stream.set_buffer(arena.shared_ref(o_v, b_kv), 2);
          stream.set_buffer(arena.shared_ref(o_top, b_top), 3);
          stream.set_buffer(arena.shared_ref(o_out, b_q), 4);
          stream.set_buffer(arena.shared_ref(o_po, b_po), 5);
          stream.set_buffer(arena.shared_ref(o_pm, b_pm), 6);
          stream.set_buffer(arena.shared_ref(o_pl, b_pm), 7);
          stream.set_bytes(&ap, sizeof(ap), 8);
          stream.set_buffer(arena.shared_ref(o_q, b_q), 9);
          stream.dispatch(MTLSizeMake(1, gy, L * std::uint32_t(splits)), MTLSizeMake(tg, 1, 1));
          if (splits > 1) {
            stream.barrier();
            stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_p2", false));
            stream.set_buffer(arena.shared_ref(o_po, b_po), 0);
            stream.set_buffer(arena.shared_ref(o_pm, b_pm), 1);
            stream.set_buffer(arena.shared_ref(o_pl, b_pm), 2);
            stream.set_buffer(arena.shared_ref(o_out, b_q), 3);
            stream.set_bytes(&ap, sizeof(ap), 4);
            stream.set_buffer(arena.shared_ref(o_q, b_q), 5);
            stream.dispatch(MTLSizeMake(1, NQ, L), MTLSizeMake(32, 1, 1));
          }
          stream.commit_and_wait();
        };
        run_one("oxil_q4_qsa_attn_dense_p1", NQ, 32u, o_o_ref);
        run_one("oxil_q4_qsa_attn_dense_gqa8_p1", NKV, 128u, o_o_mma);
        const auto* r = static_cast<const std::uint16_t*>(arena.shared_ptr(o_o_ref));
        const auto* m = static_cast<const std::uint16_t*>(arena.shared_ptr(o_o_mma));
        double e2 = 0.0, r2 = 0.0;
        float max_d = 0.0f;
        for (std::size_t i = 0; i < b_q / 2u; ++i) {
          const float rf = bf16_to_f32_q(r[i]), mf = bf16_to_f32_q(m[i]);
          const float d = std::fabs(rf - mf);
          max_d = std::max(max_d, d);
          e2 += double(d) * d;
          r2 += double(rf) * rf;
        }
        const double rel = std::sqrt(e2) / (std::sqrt(r2) + 1e-12);
        if (rel > 5e-3) {
          throw std::runtime_error(
              "QSA dense_gqa8_p1 mismatch L=" + std::to_string(L) + " splits=" + std::to_string(splits) +
              " sparse=" + std::to_string(sparse) + " rel=" + std::to_string(rel) +
              " max=" + std::to_string(max_d));
        }
      }
    }
  }
}

void verify_qsa_tq4_mma_parity(id<MTLDevice> dev) {
  static constexpr float kCent[16] = {
      -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
      -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
       0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
       1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f,
  };
  constexpr std::uint32_t NQ = 8u, NKV = 1u, D = 256u, KV_CAP = 128u, PAST = 70u, L = 8u;
  for (std::int32_t splits : {1, 8}) {
    OxilArena arena(dev, 64ULL << 10, 8ULL << 20);
    OxilCommandStream stream(false, /*attach_weights=*/false);
    QsaBump shb;
    const std::uint64_t b_q = std::uint64_t(NQ) * L * D * 2u;
    const std::uint64_t b_kc = std::uint64_t(NKV) * KV_CAP * (D / 2u);
    const std::uint64_t b_ks = std::uint64_t(NKV) * KV_CAP * 4u * 2u;
    const std::uint64_t b_po = std::uint64_t(NQ) * L * std::uint64_t(splits) * D * 4u;
    const std::uint64_t b_pm = std::uint64_t(NQ) * L * std::uint64_t(splits) * 4u;
    const auto o_q = shb.alloc(b_q), o_kc = shb.alloc(b_kc), o_ks = shb.alloc(b_ks);
    const auto o_vc = shb.alloc(b_kc), o_vs = shb.alloc(b_ks), o_top = shb.alloc(64u);
    const auto o_out = shb.alloc(b_q), o_po = shb.alloc(b_po), o_pm = shb.alloc(b_pm), o_pl = shb.alloc(b_pm);
    QsaRng rng;
    auto* qp = static_cast<std::uint16_t*>(arena.shared_ptr(o_q));
    for (std::size_t i = 0; i < b_q / 2u; ++i) qp[i] = f32_to_bf16_q(rng.next_f() * 2.0f);
    auto* kc = static_cast<std::uint8_t*>(arena.shared_ptr(o_kc));
    auto* vc = static_cast<std::uint8_t*>(arena.shared_ptr(o_vc));
    for (std::size_t i = 0; i < b_kc; ++i) { kc[i] = rng.next_u8(); vc[i] = rng.next_u8(); }
    auto* ks = static_cast<__fp16*>(arena.shared_ptr(o_ks));
    auto* vs = static_cast<__fp16*>(arena.shared_ptr(o_vs));
    for (std::size_t i = 0; i < b_ks / 2u; ++i) {
      ks[i] = __fp16(0.5f + 0.5f * std::fabs(rng.next_f()));
      vs[i] = __fp16(0.5f + 2.0f * std::fabs(rng.next_f()));
    }
    Q4QsaAttnP ap{L, NQ, NKV, D, KV_CAP, static_cast<std::int32_t>(PAST), 0u, 4, 16, 0, splits,
                  1.0f / std::sqrt(float(D)), 1u, 0u, 0u, 0u, {}};
    stream.begin();
    stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_tq4_p1", false));
    stream.set_buffer(arena.shared_ref(o_q, b_q), 0);
    stream.set_buffer(arena.shared_ref(o_kc, b_kc), 1);
    stream.set_buffer(arena.shared_ref(o_ks, b_ks), 2);
    stream.set_buffer(arena.shared_ref(o_vc, b_kc), 3);
    stream.set_buffer(arena.shared_ref(o_vs, b_ks), 4);
    stream.set_buffer(arena.shared_ref(o_top, 64u), 5);
    stream.set_buffer(arena.shared_ref(o_out, b_q), 6);
    stream.set_buffer(arena.shared_ref(o_po, b_po), 7);
    stream.set_buffer(arena.shared_ref(o_pm, b_pm), 8);
    stream.set_buffer(arena.shared_ref(o_pl, b_pm), 9);
    stream.set_bytes(&ap, sizeof(ap), 10);
    stream.set_buffer(arena.shared_ref(o_q, b_q), 11);
    stream.dispatch(MTLSizeMake(1, NKV, L * std::uint32_t(splits)), MTLSizeMake(128, 1, 1));
    if (splits > 1) {
      stream.barrier();
      stream.set_pipeline(get_q4_qsa_attn_pso("oxil_q4_qsa_attn_p2", false));
      stream.set_buffer(arena.shared_ref(o_po, b_po), 0);
      stream.set_buffer(arena.shared_ref(o_pm, b_pm), 1);
      stream.set_buffer(arena.shared_ref(o_pl, b_pm), 2);
      stream.set_buffer(arena.shared_ref(o_out, b_q), 3);
      stream.set_bytes(&ap, sizeof(ap), 4);
      stream.set_buffer(arena.shared_ref(o_q, b_q), 5);
      stream.dispatch(MTLSizeMake(1, NQ, L), MTLSizeMake(32, 1, 1));
    }
    stream.commit_and_wait();

    // CPU exact FP32 Hadamard TQ4 reference.
    const auto* got = static_cast<const std::uint16_t*>(arena.shared_ptr(o_out));
    double e2 = 0.0, r2 = 0.0;
    float max_d = 0.0f;
    for (std::uint32_t q_idx = 0; q_idx < L; ++q_idx) {
      const std::uint32_t q_end = PAST + q_idx + 1u;
      for (std::uint32_t qh = 0; qh < NQ; ++qh) {
        float qh_rot[D];
        for (std::uint32_t d = 0; d < D; ++d) {
          qh_rot[d] = bf16_to_f32_q(qp[(qh * L + q_idx) * D + d]) * q4_tq4_sign_cpu(d);
        }
        for (int b = 0; b < 4; ++b) fwht64_cpu(qh_rot + b * 64);
        std::vector<float> scores(q_end, 0.0f);
        float mx = -1e30f;
        for (std::uint32_t t = 0; t < q_end; ++t) {
          float dot = 0.0f;
          for (std::uint32_t b = 0; b < 4u; ++b) {
            const float sc = float(ks[t * 4u + b]);
            for (std::uint32_t j = 0; j < 32u; ++j) {
              const std::uint8_t byte = kc[t * 128u + b * 32u + j];
              dot += qh_rot[b * 64u + j * 2u] * (kCent[byte & 0xFu] * sc);
              dot += qh_rot[b * 64u + j * 2u + 1u] * (kCent[byte >> 4u] * sc);
            }
          }
          scores[t] = dot * ap.scale;
          mx = std::max(mx, scores[t]);
        }
        float lsum = 0.0f;
        float acc[D] = {};
        for (std::uint32_t t = 0; t < q_end; ++t) {
          const float w = std::exp(scores[t] - mx);
          lsum += w;
          for (std::uint32_t b = 0; b < 4u; ++b) {
            const float sc = float(vs[t * 4u + b]);
            for (std::uint32_t j = 0; j < 32u; ++j) {
              const std::uint8_t byte = vc[t * 128u + b * 32u + j];
              acc[b * 64u + j * 2u] += w * (kCent[byte & 0xFu] * sc);
              acc[b * 64u + j * 2u + 1u] += w * (kCent[byte >> 4u] * sc);
            }
          }
        }
        for (std::uint32_t d = 0; d < D; ++d) acc[d] /= lsum;
        for (int b = 0; b < 4; ++b) fwht64_cpu(acc + b * 64);
        for (std::uint32_t d = 0; d < D; ++d) {
          const float rf = acc[d] * q4_tq4_sign_cpu(d);
          const float gf = bf16_to_f32_q(got[(qh * L + q_idx) * D + d]);
          const float df = std::fabs(rf - gf);
          max_d = std::max(max_d, df);
          e2 += double(df) * df;
          r2 += double(rf) * rf;
        }
      }
    }
    const double rel = std::sqrt(e2) / (std::sqrt(r2) + 1e-12);
    if (rel > 6e-3) {
      throw std::runtime_error(
          "QSA tq4_p1 MMA mismatch splits=" + std::to_string(splits) +
          " rel=" + std::to_string(rel) + " max=" + std::to_string(max_d));
    }
  }
}

}  // namespace

void verify_v019_qsa_mma_kernels(id<MTLDevice> dev) {
  verify_qsa_score_blocks_mma_parity(dev);
  verify_qsa_dense_gqa8_mma_parity(dev);
  verify_qsa_tq4_mma_parity(dev);
}

}  // namespace oxil::metal
