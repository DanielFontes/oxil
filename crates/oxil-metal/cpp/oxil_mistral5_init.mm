#include "oxil_mistral5_runtime.hpp"

#include "oxil-metal/src/ffi.rs.h"
#include "shaders/mistral5_batch.hpp"
#include "shaders/mistral5_common.hpp"
#include "shaders/mistral5_dsa.hpp"
#include "shaders/mistral5_dsa_mma.hpp"
#include "shaders/mistral5_gdp.hpp"
#include "shaders/mistral5_linear.hpp"
#include "shaders/mistral5_lm_head.hpp"
#include "shaders/mistral5_moe.hpp"
#include "shaders/mistral5_moe_dedup.hpp"
#include "shaders/mistral5_moe_grouped.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>

namespace oxil::metal {

namespace {

constexpr std::size_t kWinBytes = 128ULL << 20;

// Immortal heap-allocated registry avoids C++ static destruction order races at `exit()`.
std::mutex& m5_engines_mu() { static auto* m = new std::mutex(); return *m; }
auto& m5_engines_map() {
  static auto* m = new std::unordered_map<std::uint64_t, std::unique_ptr<Mistral5EngineImpl>>();
  return *m;
}
std::uint64_t g_m5_next_handle = 1u;

inline std::size_t align_page(std::size_t n) {
  constexpr std::size_t kPage = 16384u;
  return (n + kPage - 1u) & ~(kPage - 1u);
}

}  // namespace

Mistral5EngineImpl::~Mistral5EngineImpl() {
  @autoreleasepool {
    stream.reset();
#if OXIL_HAS_METAL32_SDK
    if (@available(macOS 15.0, *)) {
      for (std::size_t i = 0u; i < stages.size(); ++i) {
        auto& st = stages[i];
        if (st.res_set) {
          if (i == 0u && stage0_res_requested) [st.res_set endResidency];
          [st.res_set removeAllAllocations];
          [st.res_set commit];
          st.res_set = nil;
        }
      }
      stage0_res_requested = false;
      if (mtp_res_set) {
        if (mtp_res_requested) [mtp_res_set endResidency];
        [mtp_res_set removeAllAllocations];
        [mtp_res_set commit];
        mtp_res_set = nil;
      }
      mtp_res_requested = false;
      if (scratch_res_set) {
        if (scratch_res_requested) [scratch_res_set endResidency];
        [scratch_res_set removeAllAllocations];
        [scratch_res_set commit];
        scratch_res_set = nil;
      }
      scratch_res_requested = false;
      for (std::size_t b = 0u; b < kSlotResBuckets; ++b) {
        if (slot_bucket_res_set[b]) {
          [slot_bucket_res_set[b] removeAllAllocations];
          [slot_bucket_res_set[b] commit];
          slot_bucket_res_set[b] = nil;
        }
      }
    }
#endif
    stages.clear();
    blocks.clear();
    mtp = M5GpuMtp{};
    lm_head = M5GpuLinear{};
    wide_readout_logit = M5BufRef{};
    final_norm = M5BufRef{};
    mtp_weight_bufs.clear();
    slots.clear();
    active_small_slab = nil; staged_experts_buf = nil; staged_eptrs_buf = nil;
    ggml_tile_w_buf = nil; ggml_tile_y_buf = nil; owned_weight_bufs.clear();
    for (auto& sh : shards) {
      sh.windows.clear();
      sh.straddle_bufs.clear();
      if (sh.mmap_ptr && sh.mmap_ptr != MAP_FAILED) {
        ::munmap(sh.mmap_ptr, sh.mmap_len);
        sh.mmap_ptr = nullptr;
      }
    }
    shards.clear();
  }
}

M5SessionSlot& Mistral5EngineImpl::active_slot() {
  return require_slot(active_slot_id);
}

const M5SessionSlot& Mistral5EngineImpl::active_slot() const {
  auto it = slots.find(active_slot_id);
  if (it == slots.end()) {
    throw std::runtime_error("oxil-metal m5: invalid active slot_id");
  }
  return *it->second;
}

M5SessionSlot& Mistral5EngineImpl::require_slot(std::uint32_t slot_id) {
  auto it = slots.find(slot_id);
  if (it == slots.end()) {
    throw std::runtime_error("oxil-metal m5: unknown slot_id");
  }
  return *it->second;
}

void Mistral5EngineImpl::ensure_slot_kv_capacity(
    M5SessionSlot& slot, std::uint32_t needed_pos, bool include_mtp) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t row_bytes = (kv_mode == 0u) ? 528u : 288u;
  bool any_grow = false;
  for (const auto& c : slot.dsa_caches) {
    if (c.cap < needed_pos) { any_grow = true; break; }
  }
  if (!any_grow && include_mtp && mtp.enabled && slot.mtp_dsa_cache.cap < needed_pos) {
    any_grow = true;
  }
  if (!any_grow) return;
  // Clear ONLY this slot's residency bucket so old KV slabs free immediately while keeping
  // Tier-1 45 GB weight residency 100% untouched!
  clear_slot_bucket(slot.slot_id);
  auto grow_one = [&](M5DsaLayerCache& c) {
    if (c.cap >= needed_pos) return;
    std::uint32_t new_cap = (c.cap == 0u) ? 4096u : c.cap;
    while (new_cap < needed_pos) {
      new_cap = (new_cap < 65536u) ? (new_cap * 2u) : (new_cap + 65536u);
    }
    id<MTLBuffer> n_kv = [dev newBufferWithLength:std::size_t(new_cap) * row_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> n_ik = [dev newBufferWithLength:std::size_t(new_cap) * 132u
                                          options:MTLResourceStorageModeShared];
    if (!n_kv || !n_ik) {
      throw std::runtime_error("oxil-metal m5: DSA KV cache allocation failed");
    }
    if (c.kv_buf && c.cap > 0u) {
      const std::size_t copy_rows = std::min<std::size_t>(c.cap, needed_pos);
      std::memcpy(n_kv.contents, c.kv_buf.contents, copy_rows * row_bytes);
      std::memcpy(n_ik.contents, c.idx_k_buf.contents, copy_rows * 132u);
    }
    c.kv_buf = n_kv;
    c.idx_k_buf = n_ik;
    c.cap = new_cap;
  };
  for (auto& c : slot.dsa_caches) grow_one(c);
  if (include_mtp && mtp.enabled) grow_one(slot.mtp_dsa_cache);
}

void Mistral5EngineImpl::ensure_kv_capacity(std::uint32_t needed_pos, bool include_mtp) {
  ensure_slot_kv_capacity(active_slot(), needed_pos, include_mtp);
}

void Mistral5EngineImpl::ensure_scratch(std::uint32_t T, std::uint32_t total_kv) {
  M5ScratchLayout dummy{};
  m5_ensure_exact_scratch(*this, T, total_kv, dummy);
}

Mistral5EngineImpl* lookup_m5_engine(std::uint64_t handle) {
  std::lock_guard<std::mutex> lk(m5_engines_mu());
  auto& map = m5_engines_map();
  auto it = map.find(handle);
  if (it == map.end()) {
    throw std::runtime_error("oxil-metal m5: invalid engine handle");
  }
  return it->second.get();
}

std::uint64_t oxil_metal_m5_create(const M5EngineInitDesc& init) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    (void)mistral5_psos();

    auto eng = std::make_unique<Mistral5EngineImpl>();
    if (init.dim == 0u || init.vocab_size == 0u || init.num_residuals == 0u ||
        init.num_residuals > 4u || init.moe_num_experts > 512u || init.moe_top_k > 16u) {
      throw std::runtime_error("oxil-metal m5: unsupported model dimensions in init descriptor");
    }
    eng->dim = init.dim;
    eng->hidden_dim = init.hidden_dim;
    eng->vocab_size = init.vocab_size;
    eng->n_heads = init.n_heads;
    eng->head_dim = init.head_dim;
    eng->num_residuals = init.num_residuals;
    eng->gdp_heads = init.gdp_heads;
    eng->gdp_hh = init.gdp_num_householder;
    eng->dsa_topk = init.dsa_topk;
    eng->dsa_idx_heads = init.dsa_idx_heads;
    eng->dsa_idx_dim = init.dsa_idx_dim;
    eng->moe_num_experts = init.moe_num_experts;
    eng->moe_top_k = init.moe_top_k;
    eng->moe_latent_dim = init.moe_latent_dim;
    eng->moe_inter_dim = init.moe_inter_dim;
    eng->kv_mode = init.kv_mode;
    eng->has_gdp_lower_bound = init.has_gdp_lower_bound;
    eng->gdp_lower_bound = init.gdp_lower_bound;
    eng->moe_bias_on_score = init.moe_bias_on_score;
    eng->norm_eps = init.norm_eps;
    eng->dsa_ln_eps = init.dsa_ln_eps;
    eng->relu2_clamp = init.relu2_clamp;
    eng->wide_max_forget = init.wide_max_forget;
    eng->moe_routed_scale = init.moe_routed_scale;

    eng->shards.reserve(init.shard_paths.size());
    for (const auto& sp : init.shard_paths) {
      std::string path(sp.data(), sp.size());
      int fd = ::open(path.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("oxil-metal m5: open shard failed: " + path);
      struct stat st{};
      if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("oxil-metal m5: fstat shard failed: " + path);
      }
      const std::size_t aligned = align_page(static_cast<std::size_t>(st.st_size));
      void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, 0);
      ::close(fd);
      if (ptr == MAP_FAILED) {
        throw std::runtime_error("oxil-metal m5: mmap shard failed: " + path);
      }
      M5MappedShard sh;
      sh.mmap_ptr = ptr;
      sh.mmap_len = aligned;
      for (std::size_t w0 = 0u; w0 < aligned; w0 += kWinBytes) {
        const std::size_t w1 = std::min<std::size_t>(aligned, w0 + kWinBytes);
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:static_cast<std::uint8_t*>(ptr) + w0
                                                   length:(w1 - w0)
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (!buf) {
          sh.windows.clear();
          ::munmap(ptr, aligned);
          throw std::runtime_error("oxil-metal m5: window newBufferWithBytesNoCopy failed: " + path);
        }
        sh.windows.push_back(M5MappedWindow{w0, w1, buf, buf.gpuAddress});
      }
      eng->mapped_shard_bytes += aligned;
      eng->shards.push_back(std::move(sh));
    }

    const bool q_fp8 = init.quantize_trunk_fp8;
    // ALL embedding lookups (trunk + MTP) run zero-copy on CPU directly from mmap_ptr
    // (supporting BF16, F16, and MLX Affine Q8/Q4 g=32/64/128 without GPU residency!).
    if (init.tok_embeddings.shard_idx >= eng->shards.size()) {
      throw std::runtime_error("oxil-metal m5: tok_embeddings shard_idx out of range");
    }
    eng->tok_emb_shard = init.tok_embeddings.shard_idx;
    eng->tok_emb_file_off = static_cast<std::size_t>(init.tok_embeddings.byte_offset);
    eng->tok_emb_bits = init.tok_emb_bits;
    eng->tok_emb_gs = (init.tok_emb_gs > 0u) ? init.tok_emb_gs : 64u;
    eng->tok_emb_sb_f16 = init.tok_emb_sb_f16;
    if (eng->tok_emb_bits == 0u || eng->tok_emb_bits == 16u) {
      const std::size_t emb_bytes = std::size_t(eng->vocab_size) * eng->dim * 2u;
      if (eng->tok_emb_file_off + emb_bytes > eng->shards[eng->tok_emb_shard].mmap_len) {
        throw std::runtime_error("oxil-metal m5: tok_embeddings range exceeds mapped shard");
      }
    } else if ((eng->tok_emb_bits >= 2u && eng->tok_emb_bits <= 6u) || eng->tok_emb_bits == 8u) {
      if ((eng->dim % eng->tok_emb_gs) != 0u || (eng->tok_emb_gs % 8u) != 0u ||
          init.tok_emb_scales.shard_idx >= eng->shards.size() ||
          init.tok_emb_biases.shard_idx >= eng->shards.size()) {
        throw std::runtime_error("oxil-metal m5: invalid affine tok_embeddings params");
      }
      eng->tok_emb_s_shard = init.tok_emb_scales.shard_idx;
      eng->tok_emb_s_off = static_cast<std::size_t>(init.tok_emb_scales.byte_offset);
      eng->tok_emb_b_shard = init.tok_emb_biases.shard_idx;
      eng->tok_emb_b_off = static_cast<std::size_t>(init.tok_emb_biases.byte_offset);
      const std::size_t q_bytes =
          std::size_t(eng->vocab_size) * ((std::size_t(eng->dim) * eng->tok_emb_bits) / 8u);
      const std::size_t sb_bytes =
          std::size_t(eng->vocab_size) * (eng->dim / eng->tok_emb_gs) * 2u;
      if (eng->tok_emb_file_off + q_bytes > eng->shards[eng->tok_emb_shard].mmap_len ||
          eng->tok_emb_s_off + sb_bytes > eng->shards[eng->tok_emb_s_shard].mmap_len ||
          eng->tok_emb_b_off + sb_bytes > eng->shards[eng->tok_emb_b_shard].mmap_len) {
        throw std::runtime_error("oxil-metal m5: affine tok_embeddings range exceeds mapped shard");
      }
    } else if ((eng->tok_emb_bits & kM5LinearGgmlFlag) != 0u) {
      const std::size_t rb = oxil_ggml_row_bytes_cpu(eng->tok_emb_bits & 0xFFu, eng->dim);
      if (rb == 0u || eng->tok_emb_file_off + std::size_t(eng->vocab_size) * rb > eng->shards[eng->tok_emb_shard].mmap_len) {
        throw std::runtime_error("oxil-metal m5: GGML tok_embeddings invalid or out of shard bounds");
      }
    } else {
      throw std::runtime_error("oxil-metal m5: unsupported tok_emb_bits");
    }
    std::vector<id<MTLBuffer>> head_bufs;
    eng->wide_readout_logit = m5_resolve_buf_ref(
        *eng, dev, init.wide_readout_logit, eng->num_residuals * 2u, head_bufs);
    eng->final_norm = m5_resolve_buf_ref(*eng, dev, init.final_norm, eng->dim * 2u, head_bufs);
    eng->lm_head = m5_resolve_linear_any(*eng, dev, init.lm_head, false, head_bufs);

    std::uint32_t gdp_cnt = 0u, dsa_cnt = 0u;
    eng->blocks.reserve(init.blocks.size());
    std::vector<std::vector<id<MTLBuffer>>> dense_block_bufs;
    std::vector<std::vector<id<MTLBuffer>>> expert_block_bufs;
    dense_block_bufs.reserve(init.blocks.size());
    expert_block_bufs.reserve(init.blocks.size());

    for (const auto& bd : init.blocks) {
      std::vector<id<MTLBuffer>> bbufs;
      std::vector<id<MTLBuffer>> ebufs;
      M5GpuBlock gb;
      gb.block_idx = bd.block_idx;
      gb.is_dsa = bd.is_dsa;
      gb.ffn_kind = bd.ffn_kind;
      gb.use_sparse = bd.use_sparse;
      gb.has_indexer = bd.has_indexer;
      gb.attn_read_logit = m5_resolve_buf_ref(*eng, dev, bd.attn_read_logit, eng->num_residuals * 2u, bbufs);
      gb.attn_write_logit = m5_resolve_buf_ref(*eng, dev, bd.attn_write_logit, eng->num_residuals * 2u, bbufs);
      gb.attn_ret_logit = m5_resolve_buf_ref(*eng, dev, bd.attn_ret_logit, eng->num_residuals * 2u, bbufs);
      gb.attn_norm = m5_resolve_buf_ref(*eng, dev, bd.attn_norm, eng->dim * 2u, bbufs);

      if (!bd.is_dsa) {
        gb.gdp_idx = gdp_cnt++;
        gb.gdp_wq = m5_resolve_linear_any(*eng, dev, bd.gdp_wq, false, bbufs);
        gb.gdp_wk = m5_resolve_linear_any(*eng, dev, bd.gdp_wk, false, bbufs);
        gb.gdp_wv = m5_resolve_linear_any(*eng, dev, bd.gdp_wv, false, bbufs);
        gb.gdp_wo_gate = m5_resolve_linear_any(*eng, dev, bd.gdp_wo_gate, false, bbufs);
        gb.gdp_w_decay = m5_resolve_linear_any(*eng, dev, bd.gdp_w_decay, false, bbufs);
        gb.gdp_w_beta = m5_resolve_linear_any(*eng, dev, bd.gdp_w_beta, false, bbufs);
        gb.gdp_wo = m5_resolve_linear_any(*eng, dev, bd.gdp_wo, false, bbufs);
        gb.gdp_q_conv = m5_resolve_buf_ref(*eng, dev, bd.gdp_q_conv, eng->gdp_heads * 128u * 4u * 2u, bbufs);
        gb.gdp_k_conv = m5_resolve_buf_ref(*eng, dev, bd.gdp_k_conv, eng->gdp_heads * eng->gdp_hh * 128u * 4u * 2u, bbufs);
        gb.gdp_v_conv = m5_resolve_buf_ref(*eng, dev, bd.gdp_v_conv, eng->gdp_heads * eng->gdp_hh * 64u * 4u * 2u, bbufs);
        gb.gdp_a_log = m5_resolve_buf_ref(*eng, dev, bd.gdp_a_log, eng->gdp_heads * 2u, bbufs);
        gb.gdp_dt_bias = m5_resolve_buf_ref(*eng, dev, bd.gdp_dt_bias, eng->gdp_heads * 2u, bbufs);
        gb.gdp_o_norm = m5_resolve_buf_ref(*eng, dev, bd.gdp_o_norm, eng->gdp_heads * 64u * 2u, bbufs);
      } else {
        gb.dsa_idx = dsa_cnt++;
        gb.dsa_wq = m5_resolve_linear_any(*eng, dev, bd.dsa_wq, q_fp8, bbufs);
        gb.dsa_wk = m5_resolve_linear_any(*eng, dev, bd.dsa_wk, q_fp8, bbufs);
        gb.dsa_wv = m5_resolve_linear_any(*eng, dev, bd.dsa_wv, q_fp8, bbufs);
        gb.dsa_wo = m5_resolve_linear_any(*eng, dev, bd.dsa_wo, q_fp8, bbufs);
        if (bd.has_indexer) {
          gb.idx_q_ln_w = m5_resolve_buf_ref(*eng, dev, bd.idx_q_ln_w, eng->dim * 2u, bbufs);
          gb.idx_q_ln_b = m5_resolve_buf_ref(*eng, dev, bd.idx_q_ln_b, eng->dim * 2u, bbufs);
          gb.idx_k_ln_w = m5_resolve_buf_ref(*eng, dev, bd.idx_k_ln_w, eng->dsa_idx_dim * 2u, bbufs);
          gb.idx_k_ln_b = m5_resolve_buf_ref(*eng, dev, bd.idx_k_ln_b, eng->dsa_idx_dim * 2u, bbufs);
          gb.idx_wq_b = m5_resolve_linear_any(*eng, dev, bd.idx_wq_b, q_fp8, bbufs);
          gb.idx_wk = m5_resolve_linear_any(*eng, dev, bd.idx_wk, false, bbufs);
          gb.idx_w_proj = m5_resolve_linear_any(*eng, dev, bd.idx_w_proj, false, bbufs);
        }
      }

      if (bd.ffn_kind != 0u) {
        gb.ffn_read_logit = m5_resolve_buf_ref(*eng, dev, bd.ffn_read_logit, eng->num_residuals * 2u, bbufs);
        gb.ffn_write_logit = m5_resolve_buf_ref(*eng, dev, bd.ffn_write_logit, eng->num_residuals * 2u, bbufs);
        gb.ffn_ret_logit = m5_resolve_buf_ref(*eng, dev, bd.ffn_ret_logit, eng->num_residuals * 2u, bbufs);
        gb.ffn_norm = m5_resolve_buf_ref(*eng, dev, bd.ffn_norm, eng->dim * 2u, bbufs);
        if (bd.ffn_kind == 1u) {
          gb.dense_w1 = m5_resolve_linear_any(*eng, dev, bd.dense_w1, q_fp8, bbufs);
          gb.dense_w2 = m5_resolve_linear_any(*eng, dev, bd.dense_w2, q_fp8, bbufs);
        } else {
          gb.shortcut_read_logit = m5_resolve_buf_ref(*eng, dev, bd.shortcut_read_logit, eng->num_residuals * 2u, bbufs);
          gb.shortcut_norm = m5_resolve_buf_ref(*eng, dev, bd.shortcut_norm, eng->dim * 2u, bbufs);
          gb.moe_gate = m5_resolve_linear_any(*eng, dev, bd.moe_gate, false, bbufs);
          gb.moe_router_bias_f32 = m5_build_router_bias_f32(*eng, dev, bd.moe_router_bias, eng->moe_num_experts, bbufs);
          gb.moe_down = m5_resolve_linear_any(*eng, dev, bd.moe_down, false, bbufs);
          gb.moe_up = m5_resolve_linear_any(*eng, dev, bd.moe_up, false, bbufs);
          gb.moe_latent_norm = m5_resolve_buf_ref(*eng, dev, bd.moe_latent_norm, eng->moe_latent_dim * 2u, bbufs);
          gb.shared_w1 = m5_resolve_linear_any(*eng, dev, bd.shared_w1, q_fp8, bbufs);
          gb.shared_w2 = m5_resolve_linear_any(*eng, dev, bd.shared_w2, q_fp8, bbufs);
          gb.expert_format = bd.expert_format;
          if (bd.expert_format == 2u) {
            gb.expert_ptrs_buf = m5_build_fitq_expert_ptrs_buf(
                *eng, dev, bd.fitq_experts, ebufs,
                gb.fitq_w1_code, gb.fitq_w2_code, gb.fitq_shared_w1_isign);
          } else if (bd.expert_format == kM5ExpertAffine) {
            gb.expert_ptrs_buf = m5_build_affine_expert_ptrs_buf(*eng, dev, bd.experts, bd.expert_meta, ebufs);
          } else if (bd.expert_format == kM5ExpertGgml) {
            gb.expert_ptrs_buf = m5_build_ggml_expert_ptrs_buf(*eng, dev, bd.experts, bd.expert_meta, ebufs, gb.fitq_w1_code, gb.fitq_w2_code);
          } else {
            gb.expert_ptrs_buf = m5_build_expert_ptrs_buf(*eng, dev, bd.experts, bd.expert_format == 1u, ebufs);
          }
          eng->owned_weight_bufs.push_back(gb.expert_ptrs_buf);
          if (bd.expert_format == 0u) {
            gb.host_mxfp4_experts.reserve(bd.experts.size());
            for (const auto& ex : bd.experts) {
              gb.host_mxfp4_experts.push_back(M5HostExpertLoc{
                  static_cast<const std::uint8_t*>(eng->shards[ex.w1_shard].mmap_ptr) + ex.w1_off,
                  static_cast<const std::uint8_t*>(eng->shards[ex.s1_shard].mmap_ptr) + ex.s1_off,
                  static_cast<const std::uint8_t*>(eng->shards[ex.w2_shard].mmap_ptr) + ex.w2_off,
                  static_cast<const std::uint8_t*>(eng->shards[ex.s2_shard].mmap_ptr) + ex.s2_off,
              });
            }
          }
        }
      }
      m5_dedup_bufs(bbufs);
      m5_dedup_bufs(ebufs);
      dense_block_bufs.push_back(std::move(bbufs));
      expert_block_bufs.push_back(std::move(ebufs));
      eng->blocks.push_back(std::move(gb));
    }

    if (init.mtp.enabled) {
      auto& m = eng->mtp;
      auto& mb = eng->mtp_weight_bufs;
      m.enabled = true;
      m.depth = init.mtp.depth;
      m.is_moe = init.mtp.is_moe;
      m.shortcut_moe = init.mtp.shortcut_moe;
      m.norm_e = m5_resolve_buf_ref(*eng, dev, init.mtp.norm_e, eng->dim * 2u, mb);
      m.norm_h = m5_resolve_buf_ref(*eng, dev, init.mtp.norm_h, eng->dim * 2u, mb);
      m.final_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.final_norm, eng->dim * 2u, mb);
      m.input_proj = m5_resolve_linear_any(*eng, dev, init.mtp.input_proj, q_fp8, mb);
      m.attn_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.attn_norm, eng->dim * 2u, mb);
      m.ffn_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.ffn_norm, eng->dim * 2u, mb);
      m.dsa_wq = m5_resolve_linear_any(*eng, dev, init.mtp.dsa_wq, q_fp8, mb);
      m.dsa_wk = m5_resolve_linear_any(*eng, dev, init.mtp.dsa_wk, q_fp8, mb);
      m.dsa_wv = m5_resolve_linear_any(*eng, dev, init.mtp.dsa_wv, q_fp8, mb);
      m.dsa_wo = m5_resolve_linear_any(*eng, dev, init.mtp.dsa_wo, q_fp8, mb);
      m.idx_q_ln_w = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_q_ln_w, eng->dim * 2u, mb);
      m.idx_q_ln_b = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_q_ln_b, eng->dim * 2u, mb);
      m.idx_k_ln_w = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_k_ln_w, eng->dsa_idx_dim * 2u, mb);
      m.idx_k_ln_b = m5_resolve_buf_ref(*eng, dev, init.mtp.idx_k_ln_b, eng->dsa_idx_dim * 2u, mb);
      m.idx_wq_b = m5_resolve_linear_any(*eng, dev, init.mtp.idx_wq_b, q_fp8, mb);
      m.idx_wk = m5_resolve_linear_any(*eng, dev, init.mtp.idx_wk, false, mb);
      m.idx_w_proj = m5_resolve_linear_any(*eng, dev, init.mtp.idx_w_proj, false, mb);
      m.shortcut_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.shortcut_norm, eng->dim * 2u, mb);
      m.moe_gate = m5_resolve_linear_any(*eng, dev, init.mtp.moe_gate, false, mb);
      m.moe_router_bias_f32 = m5_build_router_bias_f32(*eng, dev, init.mtp.moe_router_bias, eng->moe_num_experts, mb);
      m.moe_down = m5_resolve_linear_any(*eng, dev, init.mtp.moe_down, false, mb);
      m.moe_up = m5_resolve_linear_any(*eng, dev, init.mtp.moe_up, false, mb);
      m.moe_latent_norm = m5_resolve_buf_ref(*eng, dev, init.mtp.moe_latent_norm, eng->moe_latent_dim * 2u, mb);
      m.shared_w1 = m5_resolve_linear_any(*eng, dev, init.mtp.shared_w1, q_fp8, mb);
      m.shared_w2 = m5_resolve_linear_any(*eng, dev, init.mtp.shared_w2, q_fp8, mb);
      m.expert_format = init.mtp.expert_format;
      if (init.mtp.expert_format == 2u) {
        m.expert_ptrs_buf = m5_build_fitq_expert_ptrs_buf(
            *eng, dev, init.mtp.fitq_experts, mb,
            m.fitq_w1_code, m.fitq_w2_code, m.fitq_shared_w1_isign);
      } else if (init.mtp.expert_format == kM5ExpertAffine) {
        m.expert_ptrs_buf = m5_build_affine_expert_ptrs_buf(*eng, dev, init.mtp.experts, init.mtp.expert_meta, mb);
      } else if (init.mtp.expert_format == kM5ExpertGgml) {
        m.expert_ptrs_buf = m5_build_ggml_expert_ptrs_buf(*eng, dev, init.mtp.experts, init.mtp.expert_meta, mb, m.fitq_w1_code, m.fitq_w2_code);
      } else {
        m.expert_ptrs_buf = m5_build_expert_ptrs_buf(*eng, dev, init.mtp.experts, init.mtp.expert_format == 1u, mb);
      }
      eng->owned_weight_bufs.push_back(m.expert_ptrs_buf);
      m5_dedup_bufs(mb);
    }

    m5_build_stages(*eng, dense_block_bufs, expert_block_bufs, head_bufs);

    eng->num_gdp_layers = gdp_cnt;
    eng->num_dsa_layers = dsa_cnt;
    auto slot0 = m5_alloc_session_slot(*eng, 0u, 4096u);
    eng->slots.emplace(0u, std::move(slot0));
    eng->active_slot_id = 0u;
    eng->next_slot_id = 1u;
    eng->mark_slot_bucket_dirty(0u);

    eng->tok_id_buf = [dev newBufferWithLength:2048u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    eng->logits_buf = [dev newBufferWithLength:std::size_t(4u) * eng->vocab_size * sizeof(float) options:MTLResourceStorageModeShared];
    const std::size_t argmax_blocks =
        std::max<std::size_t>(256u, (std::size_t(eng->vocab_size) + 1023u) / 1024u);
    eng->argmax_v_buf = [dev newBufferWithLength:4u * argmax_blocks * sizeof(float) options:MTLResourceStorageModeShared];
    eng->argmax_i_buf = [dev newBufferWithLength:4u * argmax_blocks * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    eng->argmax_out_buf = [dev newBufferWithLength:16u * sizeof(std::uint32_t) options:MTLResourceStorageModeShared];
    if (!eng->tok_id_buf || !eng->logits_buf || !eng->argmax_v_buf ||
        !eng->argmax_i_buf || !eng->argmax_out_buf) {
      throw std::runtime_error("oxil-metal m5: step-transient buffer allocation failed");
    }
    eng->ensure_scratch(4u, 4096u);

    const char* force_m3 = std::getenv("OXIL_M5_FORCE_METAL3");
    const bool prefer_m4 =
        (!force_m3 || force_m3[0] == '0' || force_m3[0] == '\0') &&
        ctx.caps().has_metal4_queue && ctx.caps().has_residency_set;
    eng->stream = std::make_unique<OxilCommandStream>(prefer_m4, /*attach_weights=*/false);
    eng->use_metal4 = eng->stream->using_metal4();

    // Build lossless Q3 full-vocab `lm_head` draft shadow (~336 MiB, ~4 ms on GPU at boot)
    // attached ONLY to `mtp_res_set` -> cuts 3x MTP draft lm_head traffic 2.5x with 0 drop in `al`,
    // ONLY when deduplicated working set + live OS RAM leave >= 2.5 GiB KV/scratch headroom!
    const std::uint64_t ws_hw = ctx.caps().recommended_working_set_bytes;
    const std::uint64_t avail_ram = OxilContext::avail_ram_bytes();
    const std::uint64_t os_cap = (avail_ram > (4ULL << 30)) ? (avail_ram - (4ULL << 30)) : (1ULL << 30);
    const std::uint64_t eff_ws = (avail_ram > 0ULL) ? std::min(ws_hw, os_cap) : ws_hw;
    const std::uint64_t kv_res = (eff_ws >= (16ULL << 30)) ? (2ULL << 30) : (eff_ws / 10ULL);
    const std::uint64_t pin_b = (eff_ws > kv_res) ? (eff_ws - kv_res) : eff_ws;
    std::uint64_t base_union_b = 0ULL;
    if (eng->stages.size() == 1u) {
      std::vector<id<MTLBuffer>> u0 = eng->stages[0].weight_bufs;
      u0.insert(u0.end(), eng->mtp_weight_bufs.begin(), eng->mtp_weight_bufs.end());
      m5_dedup_bufs(u0);
      for (id<MTLBuffer> b : u0) base_union_b += static_cast<std::uint64_t>(b.length);
    }
    const std::size_t q3_shadow_est =
        std::size_t(eng->vocab_size) * (eng->dim / 32u) * 3u * sizeof(std::uint32_t) +
        std::size_t(eng->vocab_size) * (eng->dim / 64u) * 4u;
    const char* no_q3_draft = std::getenv("OXIL_M5_NO_Q3_DRAFT_HEAD");
    const std::uint64_t q3_budget_b = std::max(pin_b, (eff_ws > (1ULL << 30)) ? (eff_ws - (1ULL << 30)) : eff_ws);
    const bool build_q3_draft =
        (!no_q3_draft || no_q3_draft[0] == '0' || no_q3_draft[0] == '\0') &&
        eng->mtp.enabled && eng->lm_head.w_buf && (eng->dim % 64u) == 0u &&
        eng->lm_head.format != kM5GpuLinearAffine && eng->lm_head.format != kM5GpuLinearGgml &&
        eng->vocab_size >= 65536u &&
        eff_ws >= (30ULL << 30) &&
        ((eng->stages.size() == 1u) ? (base_union_b + q3_shadow_est <= q3_budget_b) : (avail_ram >= (40ULL << 30)));
    if (build_q3_draft) {
      const std::size_t n_groups = eng->dim / 64u;
      const std::size_t n_halves = eng->dim / 32u;
      const std::size_t q_bytes = std::size_t(eng->vocab_size) * n_halves * 3u * sizeof(std::uint32_t);
      const std::size_t sb_bytes = std::size_t(eng->vocab_size) * n_groups * sizeof(std::uint16_t);
      id<MTLBuffer> wq = [dev newBufferWithLength:q_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> ws = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
      id<MTLBuffer> wb = [dev newBufferWithLength:sb_bytes options:MTLResourceStorageModeShared];
      if (wq && ws && wb) {
        const auto& psos = mistral5_psos();
        auto& s = *eng->stream;
        s.begin();
#if OXIL_HAS_METAL32_SDK
        id<MTLResidencySet> tmp_rset = nil;
        if (@available(macOS 15.0, *)) {
          if (ctx.caps().has_residency_set) {
            MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
            rdesc.initialCapacity = 16;
            NSError* rerr = nil;
            tmp_rset = [dev newResidencySetWithDescriptor:rdesc error:&rerr];
            if (tmp_rset) {
              [tmp_rset addAllocation:eng->lm_head.w_buf];
              if (eng->lm_head.s_buf) [tmp_rset addAllocation:eng->lm_head.s_buf];
              if (eng->lm_head.b_buf) [tmp_rset addAllocation:eng->lm_head.b_buf];
              [tmp_rset addAllocation:wq];
              [tmp_rset addAllocation:ws];
              [tmp_rset addAllocation:wb];
              s.add_internal_residency(tmp_rset);
              [tmp_rset commit];
              s.use_residency_set(tmp_rset);
            }
          }
        }
#endif
        struct M5LmHeadQuantParamsHost { std::uint32_t V, K, fmt, sb_is_f16; };
        const M5LmHeadQuantParamsHost qp{
            eng->vocab_size, eng->dim, std::uint32_t(eng->lm_head.format),
            eng->lm_head.sb_is_f16 ? 1u : 0u};
        auto mk_b = [](id<MTLBuffer> b, std::size_t off = 0u) {
          return BufRef{reinterpret_cast<std::uintptr_t>((__bridge void*)b), off};
        };
        s.set_pipeline(psos.quant_lm_head_q3);
        s.set_buffer(mk_b(eng->lm_head.w_buf, eng->lm_head.w_off), 0u);
        s.set_buffer(
            eng->lm_head.s_buf ? mk_b(eng->lm_head.s_buf, eng->lm_head.s_off)
                               : mk_b(eng->lm_head.w_buf, eng->lm_head.w_off),
            1u);
        s.set_buffer(mk_b(wq), 2u);
        s.set_buffer(mk_b(ws), 3u);
        s.set_buffer(mk_b(wb), 4u);
        s.set_bytes(&qp, sizeof(qp), 5u);
        s.set_buffer(
            eng->lm_head.b_buf ? mk_b(eng->lm_head.b_buf, eng->lm_head.b_off)
                               : mk_b(eng->lm_head.w_buf, eng->lm_head.w_off),
            6u);
        s.dispatch(MTLSizeMake((eng->vocab_size + 3u) / 4u, 1u, 1u), MTLSizeMake(128u, 1u, 1u));
        s.commit_and_wait();
#if OXIL_HAS_METAL32_SDK
        if (@available(macOS 15.0, *)) {
          if (tmp_rset) { [tmp_rset removeAllAllocations]; [tmp_rset commit]; }
        }
#endif
        eng->draft_lm_q3_w = wq;
        eng->draft_lm_q3_s = ws;
        eng->draft_lm_q3_b = wb;
        eng->draft_lm_q3_ready = true;
        eng->owned_weight_bytes += q_bytes + 2u * sb_bytes;
        eng->mtp_weight_bufs.push_back(wq);
        eng->mtp_weight_bufs.push_back(ws);
        eng->mtp_weight_bufs.push_back(wb);
        m5_dedup_bufs(eng->mtp_weight_bufs);
      }
    }
    if (eng->mtp.enabled && !eng->draft_lm_q3_ready) {
      eng->mtp_weight_bufs.insert(eng->mtp_weight_bufs.end(), head_bufs.begin(), head_bufs.end());
      m5_dedup_bufs(eng->mtp_weight_bufs);
    }
    // Zero-copy GPU-resident `tok_embeddings` for 1-CB multi-step MTP drafting (`d=1..3`, ZERO CPU
    // syncs between draft steps!) when deduplicated working set leaves >= 2 GiB KV/scratch headroom.
    const char* no_gpu_emb = std::getenv("OXIL_M5_NO_GPU_MTP_EMBED");
    const std::uint32_t eb = eng->tok_emb_bits;  // GPU embed kernel unpacks Q4/Q8 only
    if (eng->mtp.enabled && eng->stages.size() == 1u &&
        (eb == 0u || eb == 4u || eb == 8u || eb == 16u) &&
        (!no_gpu_emb || no_gpu_emb[0] == '0' || no_gpu_emb[0] == '\0')) {
      const std::size_t emb_b = (eng->tok_emb_bits == 0u || eng->tok_emb_bits == 16u)
          ? (std::size_t(eng->vocab_size) * eng->dim * 2u)
          : (std::size_t(eng->vocab_size) * ((std::size_t(eng->dim) * eng->tok_emb_bits) / 8u));
      const std::size_t sb_b = (eb == 4u || eb == 8u)
          ? (std::size_t(eng->vocab_size) * (eng->dim / eng->tok_emb_gs) * 2u)
          : 0u;
      std::vector<id<MTLBuffer>> ubufs = eng->stages[0].weight_bufs;
      ubufs.insert(ubufs.end(), eng->mtp_weight_bufs.begin(), eng->mtp_weight_bufs.end());
      m5_dedup_bufs(ubufs);
      std::uint64_t ubytes = 0u;
      for (id<MTLBuffer> b : ubufs) ubytes += static_cast<std::uint64_t>(b.length);
      const std::uint64_t emb_budget_b = pin_b;
      if (ubytes + emb_b + 2u * sb_b <= emb_budget_b) {
        auto map_nc = [&](std::uint32_t sh_idx, std::size_t off, std::size_t len,
                          std::vector<id<MTLBuffer>>& dst) -> M5BufRef {
          auto& sh = eng->shards[sh_idx];
          const std::size_t p0 = off & ~std::size_t(16383u);
          const std::size_t p1 = std::min<std::size_t>(sh.mmap_len, align_page(off + std::max<std::size_t>(len, 1u)));
          const std::size_t plen = p1 - p0;
          if (plen > static_cast<std::size_t>(dev.maxBufferLength)) return M5BufRef{};
          id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:static_cast<std::uint8_t*>(sh.mmap_ptr) + p0
                                                   length:plen
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
          if (!b) return M5BufRef{};
          sh.straddle_bufs.push_back(b);
          dst.push_back(b);
          return M5BufRef{b, off - p0};
        };
        std::vector<id<MTLBuffer>> emb_bufs;
        M5BufRef e_ref = map_nc(eng->tok_emb_shard, eng->tok_emb_file_off, emb_b, emb_bufs);
        M5BufRef s_ref = (sb_b > 0u) ? map_nc(eng->tok_emb_s_shard, eng->tok_emb_s_off, sb_b, emb_bufs) : e_ref;
        M5BufRef b_ref = (sb_b > 0u) ? map_nc(eng->tok_emb_b_shard, eng->tok_emb_b_off, sb_b, emb_bufs) : e_ref;
        if (e_ref.buf && s_ref.buf && b_ref.buf) {
          eng->tok_embeddings = e_ref;
          eng->tok_emb_s_ref = s_ref;
          eng->tok_emb_b_ref = b_ref;
          eng->tok_emb_gpu_ready = true;
          eng->mtp_weight_bufs.insert(eng->mtp_weight_bufs.end(), emb_bufs.begin(), emb_bufs.end());
          m5_dedup_bufs(eng->mtp_weight_bufs);
        }
      }
    }

    std::lock_guard<std::mutex> lk(m5_engines_mu());
    const std::uint64_t h = g_m5_next_handle++;
    m5_engines_map().emplace(h, std::move(eng));
    return h;
  }
}

void oxil_metal_m5_destroy(std::uint64_t handle) {
  try {
    std::unique_ptr<Mistral5EngineImpl> doomed;
    {
      std::lock_guard<std::mutex> lk(m5_engines_mu());
      auto& map = m5_engines_map();
      auto it = map.find(handle);
      if (it != map.end()) { doomed = std::move(it->second); map.erase(it); }
    }
    if (doomed) { std::lock_guard<std::mutex> elk(doomed->mu); doomed->stream.reset(); }
  } catch (...) {}
}

void oxil_metal_m5_reset_cache(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  auto& sl = eng->active_slot();
  sl.kv_pos = 0u;
  sl.mtp_kv_pos = 0u;
  sl.last_spec_len = 0u;
  sl.mtp_step0_synced = false;
  eng->mtp_recent_high_tok = 0u;
  for (auto& gs : sl.gdp_states) {
    std::memset(gs.conv_state.contents, 0, gs.conv_state.length);
    std::memset(gs.ssm_state.contents, 0, gs.ssm_state.length);
  }
  std::memset(sl.saved_hidden_buf.contents, 0, sl.saved_hidden_buf.length);
}

M5MemStats oxil_metal_m5_mem_stats(std::uint64_t handle) {
  auto* eng = lookup_m5_engine(handle);
  std::lock_guard<std::mutex> lk(eng->mu);
  std::uint64_t kv_bytes = 0u;
  std::uint64_t gdp_bytes = 0u;
  for (const auto& kv : eng->slots) {
    const auto& sl = *kv.second;
    for (const auto& c : sl.dsa_caches) {
      if (c.kv_buf) kv_bytes += static_cast<std::uint64_t>(c.kv_buf.length);
      if (c.idx_k_buf) kv_bytes += static_cast<std::uint64_t>(c.idx_k_buf.length);
    }
    if (eng->mtp.enabled && sl.mtp_dsa_cache.kv_buf) {
      kv_bytes += static_cast<std::uint64_t>(
          sl.mtp_dsa_cache.kv_buf.length + sl.mtp_dsa_cache.idx_k_buf.length);
    }
    for (const auto& g : sl.gdp_states) {
      gdp_bytes += static_cast<std::uint64_t>(
          g.conv_state.length + g.ssm_state.length + g.step_conv_snap.length +
          g.spec_k_buf.length + g.spec_v_buf.length + g.spec_g_buf.length + g.spec_beta_buf.length);
    }
  }
  const auto& active = eng->active_slot();
  return M5MemStats{
      .mapped_shard_bytes = eng->mapped_shard_bytes,
      .owned_weight_bytes = eng->owned_weight_bytes,
      .kv_cache_bytes = kv_bytes,
      .gdp_state_bytes = gdp_bytes,
      .kv_pos = active.kv_pos,
      .mtp_kv_pos = active.mtp_kv_pos,
      .used_metal4 = eng->use_metal4,
  };
}

Mistral5PsoTable& mistral5_psos() {
  static auto& tbl = *new Mistral5PsoTable();
  static auto& mu = *new std::mutex();
  std::lock_guard<std::mutex> lk(mu);
  if (tbl.initialized) return tbl;
  auto& ctx = OxilContext::instance();
  const std::string c_src = build_mistral5_common_source();
  const std::string l_src = build_mistral5_linear_source();
  const std::string lh_src = build_mistral5_lm_head_source();
  const std::string g_src = build_mistral5_gdp_source();
  const std::string d_src = build_mistral5_dsa_source();
  const std::string dm_src = build_mistral5_dsa_mma_source();
  const std::string m_src = build_mistral5_moe_source();
  const std::string md_src = build_mistral5_moe_dedup_source();
  const std::string mg_src = build_mistral5_moe_grouped_source();
  const std::string bt_src = build_mistral5_batch_source();

  auto get = [&](const char* key, const std::string& src, const char* fn) {
    return ctx.get_pipeline(key, src.c_str(), fn, 31u);
  };
  tbl.embed_init = get("m5_embed_init", c_src, "oxil_m5_embed_init");
  tbl.embed_from_id = get("m5_embed_from_id_v1", c_src, "oxil_m5_embed_from_id");
  tbl.wide_read_norm = get("m5_wide_read_norm", c_src, "oxil_m5_wide_read_norm");
  tbl.wide_write = get("m5_wide_write", c_src, "oxil_m5_wide_write");
  tbl.wide_write_read_norm = get("m5_wide_write_read_norm", c_src, "oxil_m5_wide_write_read_norm");
  tbl.rmsnorm = get("m5_rmsnorm", c_src, "oxil_m5_rmsnorm");
  tbl.mtp_concat_norm = get("m5_mtp_concat_norm", c_src, "oxil_m5_mtp_concat_norm");
  tbl.add_bf16 = get("m5_add_bf16", c_src, "oxil_m5_add_bf16");
  tbl.bf16_gemv = get("m5_bf16_gemv_v2", l_src, "oxil_m5_bf16_gemv");
  tbl.bf16_gemv_t4 = get("m5_bf16_gemv_t4_v2", l_src, "oxil_m5_bf16_gemv_t4");
  tbl.fp8_gemv = get("m5_fp8_gemv_v3", l_src, "oxil_m5_fp8_gemv");
  tbl.fp8_gemv_t4 = get("m5_fp8_gemv_t4_v7", l_src, "oxil_m5_fp8_gemv_t4");
  tbl.bf16_gemm_mma = get("m5_bf16_gemm_mma_v3", l_src, "oxil_m5_bf16_gemm_mma");
  tbl.fp8_gemm_mma = get("m5_fp8_gemm_mma_v3", l_src, "oxil_m5_fp8_gemm_mma");
  tbl.fp8_lm_head_argmax = get("m5_fp8_lm_head_argmax_v7", lh_src, "oxil_m5_fp8_lm_head_argmax");
  tbl.bf16_lm_head_argmax = get("m5_bf16_lm_head_argmax_v3", lh_src, "oxil_m5_bf16_lm_head_argmax");
  tbl.quant_lm_head_q3 = get("m5_quant_lm_head_q3_v2", lh_src, "oxil_m5_quant_lm_head_q3");
  tbl.q3_lm_head_argmax = get("m5_q3_lm_head_argmax", lh_src, "oxil_m5_q3_lm_head_argmax");
  tbl.argmax_s1 = get("m5_argmax_s1", l_src, "oxil_m5_argmax_s1");
  tbl.argmax_s2 = get("m5_argmax_s2", l_src, "oxil_m5_argmax_s2");
  tbl.gdp_prep = get("m5_gdp_prep", g_src, "oxil_m5_gdp_prep");
  tbl.gdp_prep_prefill = get("m5_gdp_prep_prefill_v1", g_src, "oxil_m5_gdp_prep_prefill");
  tbl.gdp_conv_commit = get("m5_gdp_conv_commit_v1", g_src, "oxil_m5_gdp_conv_commit");
  tbl.gdp_recur_h3 = get("m5_gdp_recur_h3_v4", g_src, "oxil_m5_gdp_recur_h3");
  tbl.gdp_commit_replay = get("m5_gdp_commit_replay", g_src, "oxil_m5_gdp_commit_replay");
  tbl.gdp_gated_rmsnorm = get("m5_gdp_gated_rmsnorm", g_src, "oxil_m5_gdp_gated_rmsnorm");
  tbl.layernorm = get("m5_layernorm", d_src, "oxil_m5_layernorm");
  tbl.dsa_idx_k_write = get("m5_dsa_idx_k_write", d_src, "oxil_m5_dsa_idx_k_write");
  tbl.dsa_kv_write = get("m5_dsa_kv_write", d_src, "oxil_m5_dsa_kv_write");
  tbl.dsa_idx_scores = get("m5_dsa_idx_scores_v6", d_src, "oxil_m5_dsa_idx_scores");
  tbl.dsa_idx_scores_mma = get("m5_dsa_idx_scores_mma_v1", dm_src, "oxil_m5_dsa_idx_scores_mma");
  tbl.dsa_topk_select = get("m5_dsa_topk_select_v2", d_src, "oxil_m5_dsa_topk_select");
  tbl.dsa_attn_splitk = get("m5_dsa_attn_splitk_v4", d_src, "oxil_m5_dsa_attn_splitk");
  tbl.dsa_attn_reduce = get("m5_dsa_attn_reduce", d_src, "oxil_m5_dsa_attn_reduce");
  tbl.dsa_attn_mqa_prefill = get("m5_dsa_attn_mqa_prefill_v2", d_src, "oxil_m5_dsa_attn_mqa_prefill");
  tbl.moe_router = get("m5_moe_router", m_src, "oxil_m5_moe_router");
  tbl.moe_w1_mxfp4 = get("m5_moe_w1_mxfp4", m_src, "oxil_m5_moe_w1_mxfp4");
  tbl.moe_w2_mxfp4 = get("m5_moe_w2_mxfp4", m_src, "oxil_m5_moe_w2_mxfp4");
  tbl.moe_w2_mxfp4_par = get("m5_moe_w2_mxfp4_par_v1", m_src, "oxil_m5_moe_w2_mxfp4_par");
  tbl.moe_w1_q3 = get("m5_moe_w1_q3", m_src, "oxil_m5_moe_w1_q3");
  tbl.moe_w2_q3 = get("m5_moe_w2_q3", m_src, "oxil_m5_moe_w2_q3");
  tbl.moe_w2_q3_par = get("m5_moe_w2_q3_par_v1", m_src, "oxil_m5_moe_w2_q3_par");
  tbl.moe_bucket_compact = get("m5_moe_bucket_compact_v4", md_src, "oxil_m5_moe_bucket_compact");
  tbl.moe_w1_q3_dedup = get("m5_moe_w1_q3_dedup_v4", md_src, "oxil_m5_moe_w1_q3_dedup");
  tbl.moe_w2_q3_dedup = get("m5_moe_w2_q3_dedup_v4", md_src, "oxil_m5_moe_w2_q3_dedup");
  tbl.moe_w1_mxfp4_dedup = get("m5_moe_w1_mxfp4_dedup_v4", md_src, "oxil_m5_moe_w1_mxfp4_dedup");
  tbl.moe_w2_mxfp4_dedup = get("m5_moe_w2_mxfp4_dedup_v4", md_src, "oxil_m5_moe_w2_mxfp4_dedup");
  tbl.moe_bucket_slots = get("m5_moe_bucket_slots_v3", mg_src, "oxil_m5_moe_bucket_slots");
  tbl.moe_w1_mxfp4_grp = get("m5_moe_w1_mxfp4_grp_v3", mg_src, "oxil_m5_moe_w1_mxfp4_grp");
  tbl.moe_w2_mxfp4_grp = get("m5_moe_w2_mxfp4_grp_v3", mg_src, "oxil_m5_moe_w2_mxfp4_grp");
  tbl.moe_w1_q3_grp = get("m5_moe_w1_q3_grp_v3", mg_src, "oxil_m5_moe_w1_q3_grp");
  tbl.moe_w2_q3_grp = get("m5_moe_w2_q3_grp_v3", mg_src, "oxil_m5_moe_w2_q3_grp");
  tbl.moe_w2_reduce = get("m5_moe_w2_reduce", mg_src, "oxil_m5_moe_w2_reduce");
  tbl.moe_w2_reduce_rmsnorm = get("m5_moe_w2_reduce_rmsnorm", md_src, "oxil_m5_moe_w2_reduce_rmsnorm");
  tbl.gdp_prep_batch = get("m5_gdp_prep_batch", bt_src, "oxil_m5_gdp_prep_batch");
  tbl.gdp_recur_h3_batch = get("m5_gdp_recur_h3_batch", bt_src, "oxil_m5_gdp_recur_h3_batch");
  tbl.bf16_gemm_m8 = get("m5_bf16_gemm_m8", bt_src, "oxil_m5_bf16_gemm_m8");
  tbl.fp8_gemm_m8 = get("m5_fp8_gemm_m8_v2", bt_src, "oxil_m5_fp8_gemm_m8");
  m5_init_extra_psos(tbl);
  ctx.flush_binary_archive();
  tbl.initialized = true;
  return tbl;
}

}  // namespace oxil::metal
