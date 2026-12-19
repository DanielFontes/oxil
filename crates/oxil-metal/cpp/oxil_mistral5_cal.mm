#include "oxil_mistral5_runtime.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unistd.h>
#include <vector>

namespace oxil::metal {

namespace {

constexpr std::uint32_t kCalMaxEvalTokens = 256u;
constexpr std::uint32_t kCalMaxExperts = 512u;

inline float bf16_bits_to_f32(std::uint16_t h) {
  const std::uint32_t u = std::uint32_t(h) << 16u;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(float));
  return f;
}

inline double bf16_sq_sum(const std::uint16_t* p, std::size_t n) {
  double acc = 0.0;
  for (std::size_t i = 0u; i < n; ++i) {
    const double v = double(bf16_bits_to_f32(p[i]));
    if (std::isfinite(v)) acc += v * v;
  }
  return acc;
}

inline std::uint64_t splitmix64(std::uint64_t x) {
  x += 0x9E3779B97F4A7C15ULL;
  x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ULL;
  x = (x ^ (x >> 27u)) * 0x94D049BB133111EBULL;
  return x ^ (x >> 31u);
}

struct M5CalBlockState {
  std::uint32_t block_idx = 0;
  std::uint32_t latent_dim = 0;
  std::uint32_t top_k = 0;
  std::uint64_t total_tokens = 0;
  double routed_sq_sum = 0.0;
  double shared_sq_sum = 0.0;
  double stream_sq_sum = 0.0;
  std::uint64_t expert_hits[kCalMaxExperts] = {};
  std::vector<double> h_w1;          // [latent_dim * latent_dim] upper triangle accumulated
  std::uint32_t eval_count = 0;
  std::vector<float> eval_x_lat;     // [eval_count * latent_dim]
  std::vector<std::uint32_t> eval_topk_ids;  // [eval_count * top_k]
  std::vector<float> eval_topk_w;            // [eval_count * top_k]
};

struct M5CalGlobal {
  std::mutex mu;
  std::uint32_t latent_dim = 0;
  std::uint32_t top_k = 0;
  std::map<std::uint32_t, M5CalBlockState> blocks;
};

M5CalGlobal& cal_state() {
  static M5CalGlobal g;
  return g;
}

}  // namespace

const char* m5_cal_dump_dir() {
  const char* d = std::getenv("OXIL_M5_CAL_DUMP_DIR");
  return (d && d[0] != '\0') ? d : nullptr;
}

void m5_cal_record_pre_moe(
    std::uint32_t block_idx,
    const Mistral5EngineImpl& eng,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  if (T == 0u || eng.moe_latent_dim == 0u || eng.moe_top_k == 0u) return;
  const auto* sc = static_cast<const std::uint8_t*>(eng.scratch_buf.contents);
  const auto* x_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.ws0);
  const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(sc + L.ws9);
  const auto* topk_w = reinterpret_cast<const float*>(sc + L.ws10);
  const auto* shared_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.upd2);
  const auto* streams_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.streams);

  const std::size_t D = eng.moe_latent_dim;
  const std::size_t K = eng.moe_top_k;
  const std::size_t H_dim = eng.dim;

  std::vector<double> xd(std::size_t(T) * D);
  for (std::size_t i = 0u; i < xd.size(); ++i) {
    const double v = double(bf16_bits_to_f32(x_bf16[i]));
    xd[i] = std::isfinite(v) ? v : 0.0;
  }
  const double sh_ss = bf16_sq_sum(shared_bf16, std::size_t(T) * H_dim);
  const double st_ss =
      bf16_sq_sum(streams_bf16, std::size_t(T) * std::size_t(eng.num_residuals) * H_dim) /
      double(std::max<std::uint32_t>(eng.num_residuals, 1u));

  auto& g = cal_state();
  std::lock_guard<std::mutex> lk(g.mu);
  if (g.latent_dim != eng.moe_latent_dim || g.top_k != eng.moe_top_k) {
    g.blocks.clear();
    g.latent_dim = eng.moe_latent_dim;
    g.top_k = eng.moe_top_k;
  }
  auto& blk = g.blocks[block_idx];
  if (blk.h_w1.empty()) {
    blk.block_idx = block_idx;
    blk.latent_dim = eng.moe_latent_dim;
    blk.top_k = eng.moe_top_k;
    blk.h_w1.assign(D * D, 0.0);
    blk.eval_x_lat.reserve(std::size_t(kCalMaxEvalTokens) * D);
    blk.eval_topk_ids.reserve(std::size_t(kCalMaxEvalTokens) * K);
    blk.eval_topk_w.reserve(std::size_t(kCalMaxEvalTokens) * K);
  }
  blk.shared_sq_sum += sh_ss;
  blk.stream_sq_sum += st_ss;

  double* H = blk.h_w1.data();
  for (std::size_t t = 0u; t < T; ++t) {
    const double* xr = xd.data() + t * D;
    for (std::size_t i = 0u; i < D; ++i) {
      const double xi = xr[i];
      double* hi = H + i * D;
      for (std::size_t j = i; j < D; ++j) {
        hi[j] += xi * xr[j];
      }
    }
    const std::uint32_t* ids_t = topk_ids + t * K;
    const float* w_t = topk_w + t * K;
    for (std::size_t k = 0u; k < K; ++k) {
      if (ids_t[k] < kCalMaxExperts) blk.expert_hits[ids_t[k]] += 1u;
    }

    // Deterministic Algorithm-R reservoir sample of up to `kCalMaxEvalTokens` tokens per block.
    const std::uint64_t idx = blk.total_tokens;
    blk.total_tokens += 1u;
    if (blk.eval_count < kCalMaxEvalTokens) {
      for (std::size_t d = 0u; d < D; ++d) blk.eval_x_lat.push_back(float(xr[d]));
      for (std::size_t k = 0u; k < K; ++k) {
        blk.eval_topk_ids.push_back(ids_t[k]);
        blk.eval_topk_w.push_back(w_t[k]);
      }
      blk.eval_count += 1u;
    } else {
      const std::uint64_t slot =
          splitmix64((std::uint64_t(block_idx) << 32u) ^ idx) % (idx + 1u);
      if (slot < kCalMaxEvalTokens) {
        const std::size_t s = static_cast<std::size_t>(slot);
        float* dst_x = blk.eval_x_lat.data() + s * D;
        for (std::size_t d = 0u; d < D; ++d) dst_x[d] = float(xr[d]);
        std::memcpy(blk.eval_topk_ids.data() + s * K, ids_t, K * sizeof(std::uint32_t));
        std::memcpy(blk.eval_topk_w.data() + s * K, w_t, K * sizeof(float));
      }
    }
  }
}

void m5_cal_record_post_moe(
    std::uint32_t block_idx,
    const Mistral5EngineImpl& eng,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  if (T == 0u) return;
  const auto* sc = static_cast<const std::uint8_t*>(eng.scratch_buf.contents);
  const auto* routed_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.upd1);
  const double r_ss = bf16_sq_sum(routed_bf16, std::size_t(T) * std::size_t(eng.dim));

  auto& g = cal_state();
  std::lock_guard<std::mutex> lk(g.mu);
  auto it = g.blocks.find(block_idx);
  if (it != g.blocks.end()) {
    it->second.routed_sq_sum += r_ss;
  }
}

void m5_cal_flush_to_disk(const char* dir) {
  if (!dir || dir[0] == '\0') return;
  auto& g = cal_state();
  std::lock_guard<std::mutex> lk(g.mu);
  if (g.blocks.empty()) return;

  const std::string final_path = std::string(dir) + "/m5_cal.bin";
  const std::string tmp_path = final_path + ".tmp." + std::to_string(static_cast<long>(getpid()));
  FILE* f = std::fopen(tmp_path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "[M5_CAL] failed to open %s for writing\n", tmp_path.c_str());
    return;
  }

  bool ok = true;
  auto w_exact = [&](const void* ptr, std::size_t sz, std::size_t cnt) {
    if (ok && cnt > 0u && std::fwrite(ptr, sz, cnt, f) != cnt) ok = false;
  };
  const char magic[8] = {'M', '5', 'C', 'A', 'L', '1', '\0', '\0'};
  const std::uint32_t hdr[5] = {
      1u,
      static_cast<std::uint32_t>(g.blocks.size()),
      g.latent_dim,
      g.top_k,
      kCalMaxEvalTokens,
  };
  w_exact(magic, 1u, 8u);
  w_exact(hdr, sizeof(std::uint32_t), 5u);

  std::uint64_t sample_tokens = 0u;
  for (auto& kv : g.blocks) {
    auto& b = kv.second;
    const std::size_t D = b.latent_dim;
    for (std::size_t i = 0u; i < D; ++i) {
      for (std::size_t j = i + 1u; j < D; ++j) {
        b.h_w1[j * D + i] = b.h_w1[i * D + j];
      }
    }
    sample_tokens = b.total_tokens;
    w_exact(&b.block_idx, sizeof(std::uint32_t), 1u);
    w_exact(&b.total_tokens, sizeof(std::uint64_t), 1u);
    w_exact(&b.eval_count, sizeof(std::uint32_t), 1u);
    w_exact(&b.routed_sq_sum, sizeof(double), 1u);
    w_exact(&b.shared_sq_sum, sizeof(double), 1u);
    w_exact(&b.stream_sq_sum, sizeof(double), 1u);
    w_exact(b.expert_hits, sizeof(std::uint64_t), kCalMaxExperts);
    w_exact(b.h_w1.data(), sizeof(double), D * D);
    w_exact(b.eval_x_lat.data(), sizeof(float), std::size_t(b.eval_count) * D);
    w_exact(b.eval_topk_ids.data(), sizeof(std::uint32_t), std::size_t(b.eval_count) * b.top_k);
    w_exact(b.eval_topk_w.data(), sizeof(float), std::size_t(b.eval_count) * b.top_k);
  }

  if (std::ferror(f) != 0) ok = false;
  if (std::fclose(f) != 0) ok = false;
  if (!ok || std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    std::remove(tmp_path.c_str());
    std::fprintf(stderr, "[M5_CAL] failed to write/commit %s\n", final_path.c_str());
    return;
  }
  std::fprintf(stderr, "[M5_CAL] flushed %zu MoE blocks (%llu tokens) -> %s\n",
               g.blocks.size(),
               static_cast<unsigned long long>(sample_tokens),
               final_path.c_str());
}

}  // namespace oxil::metal
