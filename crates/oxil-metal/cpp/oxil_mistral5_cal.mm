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

inline std::uint64_t env_u64(const char* name, std::uint64_t def) {
  const char* s = std::getenv(name);
  if (!s || s[0] == '\0') return def;
  char* end = nullptr;
  const unsigned long long v = std::strtoull(s, &end, 10);
  return (end != s && v > 0ULL) ? static_cast<std::uint64_t>(v) : def;
}

inline void append_raw_bytes(const std::string& path, const void* ptr, std::size_t bytes) {
  if (bytes == 0u) return;
  FILE* f = std::fopen(path.c_str(), "ab");
  if (!f) {
    std::fprintf(stderr, "[M5_ACT] failed to open %s for append\n", path.c_str());
    return;
  }
  (void)std::fwrite(ptr, 1u, bytes, f);
  (void)std::fclose(f);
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

struct M5W2DiagBlockState {
  std::uint32_t block_idx = 0;
  std::uint32_t num_experts = 0;
  std::uint32_t inter_dim = 0;
  std::vector<std::uint64_t> hits;   // [num_experts]
  std::vector<double> sq_sum;        // [num_experts * inter_dim]
};

struct M5ActDumpState {
  std::uint32_t latent_dim = 0;
  std::uint32_t shared_inter_dim = 0;
  std::uint32_t dim = 0;
  std::uint64_t final_tokens = 0;
  std::map<std::uint32_t, std::uint64_t> z_tokens;
  std::map<std::uint32_t, std::uint64_t> hsh_tokens;
  std::map<std::uint32_t, std::uint64_t> hsh_seen;
};

struct M5CalGlobal {
  std::mutex mu;
  std::uint32_t latent_dim = 0;
  std::uint32_t top_k = 0;
  std::map<std::uint32_t, M5CalBlockState> blocks;
  std::map<std::uint32_t, M5W2DiagBlockState> w2_blocks;
  M5ActDumpState act;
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

const char* m5_act_dump_dir() {
  const char* d = std::getenv("OXIL_M5_ACT_DUMP_DIR");
  return (d && d[0] != '\0') ? d : nullptr;
}

const char* m5_w2_diag_dir() {
  const char* d = std::getenv("OXIL_M5_W2_DIAG_DIR");
  return (d && d[0] != '\0') ? d : nullptr;
}

void m5_cal_record_pre_moe(
    std::uint32_t block_idx,
    std::uint32_t shared_inter_dim,
    const Mistral5EngineImpl& eng,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  if (T == 0u || eng.moe_latent_dim == 0u || eng.moe_top_k == 0u) return;
  const char* cal_dir = m5_cal_dump_dir();
  const char* act_dir = m5_act_dump_dir();
  const auto* sc = static_cast<const std::uint8_t*>(eng.scratch_buf.contents);

  if (act_dir && shared_inter_dim > 0u) {
    const std::uint64_t max_tok = env_u64("OXIL_M5_ACT_MAX_TOKENS", 8192u);
    const std::uint64_t hsh_stride = env_u64("OXIL_M5_ACT_HSH_STRIDE", 2u);
    const auto* hsh_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.ws1);
    auto& g = cal_state();
    std::lock_guard<std::mutex> lk(g.mu);
    g.act.latent_dim = eng.moe_latent_dim;
    g.act.shared_inter_dim = shared_inter_dim;
    g.act.dim = eng.dim;
    std::uint64_t& seen = g.act.hsh_seen[block_idx];
    std::uint64_t& written = g.act.hsh_tokens[block_idx];
    const std::uint64_t cap_hsh = (max_tok + hsh_stride - 1u) / hsh_stride;
    if (written < cap_hsh) {
      std::vector<std::uint16_t> chunk;
      chunk.reserve((std::size_t(T) / hsh_stride + 2u) * shared_inter_dim);
      for (std::uint32_t t = 0u; t < T; ++t) {
        if ((seen % hsh_stride) == 0u && written < cap_hsh) {
          const std::uint16_t* row = hsh_bf16 + std::size_t(t) * shared_inter_dim;
          chunk.insert(chunk.end(), row, row + shared_inter_dim);
          written += 1u;
        }
        seen += 1u;
      }
      if (!chunk.empty()) {
        const std::string p =
            std::string(act_dir) + "/hsh_b" + std::to_string(block_idx) + ".bf16";
        append_raw_bytes(p, chunk.data(), chunk.size() * sizeof(std::uint16_t));
      }
    }
  }

  if (!cal_dir) return;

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
    std::uint8_t expert_format,
    const Mistral5EngineImpl& eng,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  if (T == 0u) return;
  const char* cal_dir = m5_cal_dump_dir();
  const char* act_dir = m5_act_dump_dir();
  const char* w2_dir = m5_w2_diag_dir();
  const auto* sc = static_cast<const std::uint8_t*>(eng.scratch_buf.contents);

  if (act_dir && eng.moe_latent_dim > 0u) {
    // FITQ writes post-RMSNorm routed latent into `L.ws0`; MXFP4/Q3 writes it into `L.ws7`.
    const std::size_t z_off = (expert_format == 2u) ? L.ws0 : L.ws7;
    const auto* z_bf16 = reinterpret_cast<const std::uint16_t*>(sc + z_off);
    const std::uint64_t max_tok = env_u64("OXIL_M5_ACT_MAX_TOKENS", 8192u);
    auto& g = cal_state();
    std::lock_guard<std::mutex> lk(g.mu);
    g.act.latent_dim = eng.moe_latent_dim;
    g.act.dim = eng.dim;
    std::uint64_t& written = g.act.z_tokens[block_idx];
    if (written < max_tok) {
      const std::uint64_t take = std::min<std::uint64_t>(T, max_tok - written);
      const std::string p = std::string(act_dir) + "/z_b" + std::to_string(block_idx) + ".bf16";
      append_raw_bytes(
          p, z_bf16, static_cast<std::size_t>(take) * eng.moe_latent_dim * sizeof(std::uint16_t));
      written += take;
    }
  }

  if (w2_dir && expert_format != 2u && eng.moe_inter_dim > 0u && eng.moe_num_experts > 0u) {
    // On MXFP4/Q3 (`expert_format != 2`), `L.ws2` holds `[T * top_k, inter_dim]` BF16 post-ReLU^2
    // exact inputs to `w2`, indexed by `slot = t * top_k + k` with expert ID in `L.ws9[slot]`.
    const auto* mid_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.ws2);
    const auto* topk_ids = reinterpret_cast<const std::uint32_t*>(sc + L.ws9);
    const std::size_t M = std::size_t(T) * eng.moe_top_k;
    const std::size_t I = eng.moe_inter_dim;
    const std::uint32_t E = eng.moe_num_experts;
    auto& g = cal_state();
    std::lock_guard<std::mutex> lk(g.mu);
    auto& wb = g.w2_blocks[block_idx];
    if (wb.sq_sum.empty()) {
      wb.block_idx = block_idx;
      wb.num_experts = E;
      wb.inter_dim = static_cast<std::uint32_t>(I);
      wb.hits.assign(E, 0u);
      wb.sq_sum.assign(std::size_t(E) * I, 0.0);
    }
    for (std::size_t sl = 0u; sl < M; ++sl) {
      const std::uint32_t eid = topk_ids[sl];
      if (eid >= E) continue;
      wb.hits[eid] += 1u;
      const std::uint16_t* row = mid_bf16 + sl * I;
      double* dst = wb.sq_sum.data() + std::size_t(eid) * I;
      for (std::size_t j = 0u; j < I; ++j) {
        const double v = double(bf16_bits_to_f32(row[j]));
        if (std::isfinite(v)) dst[j] += v * v;
      }
    }
  }

  if (cal_dir) {
    const auto* routed_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.upd1);
    const double r_ss = bf16_sq_sum(routed_bf16, std::size_t(T) * std::size_t(eng.dim));
    auto& g = cal_state();
    std::lock_guard<std::mutex> lk(g.mu);
    auto it = g.blocks.find(block_idx);
    if (it != g.blocks.end()) {
      it->second.routed_sq_sum += r_ss;
    }
  }
}

void m5_cal_record_final_h(
    const Mistral5EngineImpl& eng,
    const M5ScratchLayout& L,
    std::uint32_t T) {
  const char* act_dir = m5_act_dump_dir();
  if (!act_dir || T == 0u || eng.dim == 0u) return;
  const std::uint64_t max_tok = env_u64("OXIL_M5_ACT_MAX_TOKENS", 8192u);
  const auto* sc = static_cast<const std::uint8_t*>(eng.scratch_buf.contents);
  const auto* h_bf16 = reinterpret_cast<const std::uint16_t*>(sc + L.final_h);
  auto& g = cal_state();
  std::lock_guard<std::mutex> lk(g.mu);
  g.act.dim = eng.dim;
  if (g.act.final_tokens < max_tok) {
    const std::uint64_t take = std::min<std::uint64_t>(T, max_tok - g.act.final_tokens);
    const std::string p = std::string(act_dir) + "/h_final.bf16";
    append_raw_bytes(p, h_bf16, static_cast<std::size_t>(take) * eng.dim * sizeof(std::uint16_t));
    g.act.final_tokens += take;
  }
}

void m5_cal_flush_to_disk(const char* cal_dir, const char* act_dir, const char* w2_dir) {
  auto& g = cal_state();
  std::lock_guard<std::mutex> lk(g.mu);

  if (act_dir && (!g.act.z_tokens.empty() || g.act.final_tokens > 0u)) {
    const std::string meta_path = std::string(act_dir) + "/meta.json";
    const std::string tmp_path = meta_path + ".tmp." + std::to_string(static_cast<long>(getpid()));
    if (FILE* f = std::fopen(tmp_path.c_str(), "wb")) {
      std::fprintf(
          f,
          "{\"dim\":%u,\"latent_dim\":%u,\"shared_inter_dim\":%u,\"final_tokens\":%llu,\"blocks\":[",
          g.act.dim,
          g.act.latent_dim,
          g.act.shared_inter_dim,
          static_cast<unsigned long long>(g.act.final_tokens));
      bool first = true;
      for (const auto& kv : g.act.z_tokens) {
        const auto h_it = g.act.hsh_tokens.find(kv.first);
        const std::uint64_t hn = (h_it != g.act.hsh_tokens.end()) ? h_it->second : 0u;
        std::fprintf(
            f,
            "%s{\"block_idx\":%u,\"z_tokens\":%llu,\"hsh_tokens\":%llu}",
            first ? "" : ",",
            kv.first,
            static_cast<unsigned long long>(kv.second),
            static_cast<unsigned long long>(hn));
        first = false;
      }
      std::fprintf(f, "]}\n");
      (void)std::fclose(f);
      (void)std::rename(tmp_path.c_str(), meta_path.c_str());
    }
  }

  if (w2_dir && !g.w2_blocks.empty()) {
    for (const auto& kv : g.w2_blocks) {
      const auto& wb = kv.second;
      const std::size_t E = wb.num_experts;
      const std::size_t I = wb.inter_dim;
      std::vector<float> mean_sq(E * I, 0.0f);
      for (std::size_t e = 0u; e < E; ++e) {
        const double inv = (wb.hits[e] > 0u) ? (1.0 / double(wb.hits[e])) : 0.0;
        const double* src = wb.sq_sum.data() + e * I;
        float* dst = mean_sq.data() + e * I;
        for (std::size_t j = 0u; j < I; ++j) {
          dst[j] = static_cast<float>(src[j] * inv);
        }
      }
      const std::string fp =
          std::string(w2_dir) + "/w2_diag_b" + std::to_string(wb.block_idx) + ".f32";
      const std::string tp = fp + ".tmp." + std::to_string(static_cast<long>(getpid()));
      if (FILE* f = std::fopen(tp.c_str(), "wb")) {
        const bool ok = std::fwrite(mean_sq.data(), sizeof(float), mean_sq.size(), f) == mean_sq.size();
        (void)std::fclose(f);
        if (ok) (void)std::rename(tp.c_str(), fp.c_str());
        else std::remove(tp.c_str());
      }
      const std::string hp =
          std::string(w2_dir) + "/w2_hits_b" + std::to_string(wb.block_idx) + ".u64";
      const std::string htp = hp + ".tmp." + std::to_string(static_cast<long>(getpid()));
      if (FILE* f = std::fopen(htp.c_str(), "wb")) {
        const bool ok = std::fwrite(wb.hits.data(), sizeof(std::uint64_t), wb.hits.size(), f) == wb.hits.size();
        (void)std::fclose(f);
        if (ok) (void)std::rename(htp.c_str(), hp.c_str());
        else std::remove(htp.c_str());
      }
    }
  }

  if (!cal_dir || cal_dir[0] == '\0' || g.blocks.empty()) return;

  const std::string final_path = std::string(cal_dir) + "/m5_cal.bin";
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
