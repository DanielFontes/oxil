#include "oxil_univ.hpp"
#include "oxil_ggml.hpp"
#include "oxil_memory_policy.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"
#include "shaders/univ_attn.hpp"
#include "shaders/univ_dflash.hpp"
#include "shaders/univ_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>

namespace oxil::metal {

namespace {

constexpr std::size_t kMaxWinBytes = 1024ULL << 20;

std::mutex& univ_mu() { static auto* m = new std::mutex(); return *m; }
auto& univ_engines() {
  static auto* m = new std::unordered_map<std::uint64_t, std::unique_ptr<UnivEngineImpl>>();
  return *m;
}
std::uint64_t g_univ_next = 1u;

inline std::size_t align_page(std::size_t n) { return (n + 16383u) & ~std::size_t(16383u); }
inline std::size_t align128(std::size_t n) { return (n + 127u) & ~std::size_t(127u); }
inline std::size_t shard_win_bytes(id<MTLDevice> dev) {
  return std::max<std::size_t>(std::min(kMaxWinBytes, static_cast<std::size_t>(dev.maxBufferLength) & ~std::size_t(16383u)), 128ULL << 20);
}

struct UnivShardMeta {
  std::size_t file_len = 0u;
  bool skip_nocopy = false;
};

struct UnivAlignedSlabAlloc {
  id<MTLBuffer> cur = nil;
  std::size_t cursor = 0u;
  std::size_t cap = 0u;
  std::size_t min_nocopy_align = 16u;
  std::vector<UnivShardMeta> meta;

  BufRef copy(id<MTLDevice> dev, const void* src, std::size_t nbytes,
              std::vector<id<MTLBuffer>>& owner) {
    const std::size_t need = align128(std::max<std::size_t>(nbytes, 16u));
    if (should_use_dedicated_slab_buffer(need)) {
      const std::size_t alloc_sz = align_page(need);
      id<MTLBuffer> nb = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
      if (!nb) throw std::runtime_error("oxil-metal univ: aligned weight slab allocation failed");
      std::memcpy(nb.contents, src, nbytes);
      OxilContext::instance().pin_weight_buffer(nb);
      owner.push_back(nb);
      return OxilArena::wrap(nb, 0u, nbytes);
    }
    if (!cur || cursor + need > cap) {
      const std::size_t alloc_sz = std::max(kUnivSmallSlabBytes, align_page(need));
      id<MTLBuffer> nb = [dev newBufferWithLength:alloc_sz options:MTLResourceStorageModeShared];
      if (!nb) throw std::runtime_error("oxil-metal univ: aligned weight slab allocation failed");
      OxilContext::instance().pin_weight_buffer(nb);
      owner.push_back(nb);
      cur = nb; cursor = 0u; cap = alloc_sz;
    }
    const std::size_t off = cursor;
    std::memcpy(static_cast<char*>(cur.contents) + off, src, nbytes);
    cursor += need;
    return OxilArena::wrap(cur, off, nbytes);
  }
};

std::vector<std::uint64_t> compute_shard_ref_bytes(const UnivInitDesc& desc) {
  const std::size_t n = desc.shard_paths.size();
  std::vector<std::uint64_t> ref(n, 0ULL);
  std::unordered_set<std::uint64_t> seen;
  seen.reserve(desc.layers.size() * 32u + 64u);
  auto add_sl = [&](std::uint32_t sh, std::uint64_t off, std::uint64_t nb) {
    if (sh >= n || nb == 0ULL) return;
    const std::uint64_t key = (std::uint64_t(sh) << 48u) | (off & 0xFFFFFFFFFFFFULL);
    if (seen.insert(key).second) ref[sh] += nb;
  };
  auto add_b = [&](const UnivBufDesc& d, std::uint64_t nb) {
    if (d.present) add_sl(d.shard, d.off, d.is_f32 ? (nb * 2ULL) : nb);
  };
  auto add_l = [&](const UnivLinearDesc& d) {
    if (!d.present) return;
    if (d.weight_format == 2u) {
      add_sl(d.w_shard, d.w_off, std::uint64_t(d.rows) * std::uint64_t(oxil_ggml_row_bytes_cpu(d.ggml_type, d.cols)));
    } else if (d.weight_format == 1u) {
      add_sl(d.w_shard, d.w_off, std::uint64_t(d.rows) * std::uint64_t(d.cols));
      if (d.scale_block_r > 0u && d.scale_block_c > 0u) {
        const std::uint64_t sr = (std::uint64_t(d.rows) + d.scale_block_r - 1ULL) / d.scale_block_r;
        const std::uint64_t sc = (std::uint64_t(d.cols) + d.scale_block_c - 1ULL) / d.scale_block_c;
        add_sl(d.s_shard, d.s_off, sr * sc * ((d.scale_dtype == 0u) ? 4ULL : 2ULL));
      }
    } else if (d.bits == 0u) {
      add_sl(d.w_shard, d.w_off, std::uint64_t(d.rows) * std::uint64_t(d.cols) * 2ULL);
    } else {
      const std::uint32_t gs = (d.gs > 0u) ? d.gs : 64u;
      const std::uint64_t sb = std::uint64_t(d.rows) * std::uint64_t(d.cols / gs) * 2ULL;
      add_sl(d.w_shard, d.w_off, std::uint64_t(d.rows) * (std::uint64_t(d.cols) * d.bits / 8ULL));
      add_sl(d.s_shard, d.s_off, sb); add_sl(d.b_shard, d.b_off, sb);
    }
  };
  const std::uint64_t hb = std::uint64_t(desc.hidden_size) * 2ULL;
  const std::uint64_t db = std::uint64_t(desc.head_dim) * 2ULL;
  add_l(desc.embed_tokens); add_b(desc.final_norm, hb); add_l(desc.lm_head);
  for (const auto& ld : desc.layers) {
    add_b(ld.input_norm, hb); add_b(ld.post_attn_norm, hb); add_b(ld.pre_ffn_norm, hb);
    add_b(ld.post_ffn_norm, hb); add_b(ld.q_norm, db); add_b(ld.k_norm, db);
    add_l(ld.q_proj); add_l(ld.k_proj); add_l(ld.v_proj); add_l(ld.o_proj);
    add_l(ld.attn_gate_proj); add_l(ld.gate_proj); add_l(ld.up_proj); add_l(ld.down_proj);
  }
  if (desc.dflash.enabled) {
    const auto& d = desc.dflash;
    const std::uint64_t dhb = std::uint64_t(d.hidden_size) * 2ULL, ddb = std::uint64_t(d.head_dim) * 2ULL;
    add_l(d.fc); add_b(d.hidden_norm, dhb); add_b(d.final_norm, dhb);
    if (d.selector_hidden_proj.present && d.selector_pred_cb.present &&
        d.selector_succ_cb.present && d.selector_rank > 0u && d.selector_top_k == 16u) {
      const std::uint64_t cb_b = std::uint64_t(desc.vocab_size) * std::uint64_t(d.selector_rank) * 2ULL;
      add_l(d.selector_hidden_proj); add_b(d.selector_pred_cb, cb_b); add_b(d.selector_succ_cb, cb_b);
    }
    const std::uint64_t cv_b = 2ULL * std::uint64_t(d.conv_taps) * dhb;
    for (const auto& l : d.layers) {
      add_b(l.input_norm, dhb); add_b(l.post_attn_norm, dhb); add_b(l.q_norm, ddb); add_b(l.k_norm, ddb);
      add_l(l.q_proj); add_l(l.k_proj); add_l(l.v_proj); add_l(l.o_proj);
      add_l(l.gate_proj); add_l(l.up_proj); add_l(l.down_proj);
      if (l.attn_conv_base.present && l.attn_conv_proj.present) { add_b(l.attn_conv_base, cv_b); add_l(l.attn_conv_proj); }
      if (l.mlp_conv_base.present && l.mlp_conv_proj.present) { add_b(l.mlp_conv_base, cv_b); add_l(l.mlp_conv_proj); }
    }
  }
  return ref;
}

UnivShardMap map_shard(const std::string& path, id<MTLDevice> dev, bool advise_willneed,
                       std::size_t& out_file_len) {
  UnivShardMap sm;
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("oxil-metal univ: cannot open shard " + path);
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    throw std::runtime_error("oxil-metal univ: invalid shard size " + path);
  }
  out_file_len = static_cast<std::size_t>(st.st_size);
  sm.mmap_len = align_page(out_file_len);
  void* ptr = ::mmap(nullptr, sm.mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (ptr == MAP_FAILED) throw std::runtime_error("oxil-metal univ: mmap failed " + path);
  if (advise_willneed) ::madvise(ptr, sm.mmap_len, MADV_WILLNEED);
  sm.mmap_ptr = ptr;
  const std::size_t wb = shard_win_bytes(dev);
  sm.windows.assign((sm.mmap_len + wb - 1u) / wb, nil);
  return sm;
}

BufRef slice_shard(
    std::vector<UnivShardMap>& shards, UnivAlignedSlabAlloc& slab, id<MTLDevice> dev,
    std::uint32_t shard_idx, std::uint64_t off, std::uint64_t nbytes) {
  if (nbytes == 0u || shard_idx >= shards.size()) return BufRef{};
  UnivShardMap& sm = shards[shard_idx];
  const std::size_t file_len = (shard_idx < slab.meta.size()) ? slab.meta[shard_idx].file_len : sm.mmap_len;
  const bool skip_nocopy = (shard_idx < slab.meta.size()) && slab.meta[shard_idx].skip_nocopy;
  if (!sm.mmap_ptr || off > file_len || nbytes > file_len - off) {
    throw std::runtime_error("oxil-metal univ: tensor slice exceeds shard length");
  }
  const std::size_t wb = shard_win_bytes(dev);
  const std::size_t win_idx = static_cast<std::size_t>(off / wb);
  const std::size_t win_off = static_cast<std::size_t>(off % wb);
  const std::size_t raw_win_len = std::min(wb, sm.mmap_len - win_idx * wb);
  if (!skip_nocopy && nbytes <= (raw_win_len - win_off) && (win_off % slab.min_nocopy_align) == 0u) {
    if (!sm.windows[win_idx]) {
      const std::size_t base = win_idx * wb;
      const std::size_t len = align_page(raw_win_len);
      id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:static_cast<char*>(sm.mmap_ptr) + base
                                                 length:len
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
      if (!buf) {
        buf = [dev newBufferWithBytes:static_cast<char*>(sm.mmap_ptr) + base
                               length:raw_win_len
                              options:MTLResourceStorageModeShared];
      }
      if (!buf) throw std::runtime_error("oxil-metal univ: lazy window MTLBuffer creation failed");
      OxilContext::instance().pin_weight_buffer(buf);
      sm.windows[win_idx] = buf;
    }
    return OxilArena::wrap(sm.windows[win_idx], win_off, nbytes);
  }
  return slab.copy(dev, static_cast<const char*>(sm.mmap_ptr) + off,
                   static_cast<std::size_t>(nbytes), sm.straddle_bufs);
}

UnivGpuLinear map_linear(
    UnivEngineImpl& eng, std::vector<UnivShardMap>& shards, UnivAlignedSlabAlloc& slab,
    id<MTLDevice> dev, const UnivLinearDesc& d) {
  UnivGpuLinear out;
  out.present = d.present;
  if (!d.present) return out;
  if (d.weight_format == 1u) {
    (void)try_map_univ_fp8_linear(shards, dev, d, out);
    return out;
  }
  if (d.weight_format == 2u) {
    const std::size_t row_b = oxil_ggml_row_bytes_cpu(d.ggml_type, d.cols);
    const BufRef w_ref = slice_shard(shards, slab, dev, d.w_shard, d.w_off, std::uint64_t(d.rows) * std::uint64_t(row_b));
    return finish_univ_ggml_linear(eng, dev, d, w_ref);
  }
  out.rows = d.rows; out.cols = d.cols; out.bits = d.bits; out.gs = d.gs; out.is_f16 = d.is_f16;
  if (d.bits == 0u) {
    out.w = slice_shard(shards, slab, dev, d.w_shard, d.w_off, std::uint64_t(d.rows) * d.cols * 2ULL);
  } else {
    const std::uint64_t wb = std::uint64_t(d.rows) * (std::uint64_t(d.cols) * d.bits / 8ULL);
    const std::uint64_t sb = std::uint64_t(d.rows) * std::uint64_t(d.cols / d.gs) * 2ULL;
    out.w = slice_shard(shards, slab, dev, d.w_shard, d.w_off, wb);
    out.s = slice_shard(shards, slab, dev, d.s_shard, d.s_off, sb);
    out.b = slice_shard(shards, slab, dev, d.b_shard, d.b_off, sb);
  }
  return out;
}

UnivGpuNorm map_norm(
    std::vector<UnivShardMap>& shards, UnivAlignedSlabAlloc& slab,
    id<MTLDevice> dev, const UnivBufDesc& d, std::uint32_t elems) {
  if (d.present && d.is_f32) return map_univ_f32_norm_to_bf16(shards, dev, d, elems);
  UnivGpuNorm out;
  out.present = d.present; out.is_f16 = d.is_f16;
  if (!d.present) return out;
  out.buf = slice_shard(shards, slab, dev, d.shard, d.off, std::uint64_t(elems) * 2ULL);
  return out;
}

void unpack_conv_base_to_f32(
    const std::vector<UnivShardMap>& shards, const UnivAlignedSlabAlloc& slab,
    id<MTLDevice> dev, const UnivBufDesc& d, std::uint32_t taps, std::uint32_t H,
    __strong id<MTLBuffer>& out_s0, __strong id<MTLBuffer>& out_s1) {
  const std::size_t side_elems = std::size_t(taps) * std::size_t(H);
  const std::size_t total_bytes = 2u * side_elems * 2u;
  if (d.shard >= shards.size()) throw std::runtime_error("oxil-metal univ: invalid conv shard");
  const UnivShardMap& sm = shards[d.shard];
  const std::size_t file_len = (d.shard < slab.meta.size()) ? slab.meta[d.shard].file_len : sm.mmap_len;
  if (!sm.mmap_ptr || d.off > file_len || total_bytes > file_len - d.off) {
    throw std::runtime_error("oxil-metal univ: conv base_kernel slice out of bounds");
  }
  const auto* raw = reinterpret_cast<const std::uint16_t*>(static_cast<const char*>(sm.mmap_ptr) + d.off);
  std::vector<float> s0(side_elems), s1(side_elems);
  auto cvt = [f16 = d.is_f16](std::uint16_t u) -> float {
    if (!f16) { std::uint32_t bits = std::uint32_t(u) << 16u; float f = 0.0f; std::memcpy(&f, &bits, 4); return f; }
    const __fp16 h = *reinterpret_cast<const __fp16*>(&u);
    return static_cast<float>(h);
  };
  for (std::size_t i = 0u; i < side_elems; ++i) { s0[i] = cvt(raw[i]); s1[i] = cvt(raw[side_elems + i]); }
  out_s0 = [dev newBufferWithBytes:s0.data() length:side_elems * sizeof(float) options:MTLResourceStorageModeShared];
  out_s1 = [dev newBufferWithBytes:s1.data() length:side_elems * sizeof(float) options:MTLResourceStorageModeShared];
  OxilContext::instance().pin_weight_buffer(out_s0);
  OxilContext::instance().pin_weight_buffer(out_s1);
}

}  // namespace

UnivEngineImpl::~UnivEngineImpl() {
  @autoreleasepool {
    if (stream_tail) stream_tail->abort();
    if (stream) stream->abort();
    stream_tail.reset(); stream.reset(); res_cache.clear();
    tail_arena.reset(); arena.reset(); slots.clear(); dflash.layers.clear();
    dflash.tap_buf = nil; dflash.ahead_hidden_buf = nil; dflash.ahead_state_buf = nil;
    dflash.accept_res_buf = nil; attn_partial_out = nil; attn_partial_m = nil; attn_partial_l = nil;
    batch_lanes_buf = nil; tok_ids_buf = nil; logits_bf16_buf = nil; logits_f32_buf = nil;
    sample_pen_buf = nil; sample_mask_buf = nil; ggml_tile_w_buf = nil; ggml_tile_y_buf = nil; owned_bufs.clear();
    for (auto& sh : shards) {
      sh.windows.clear(); sh.straddle_bufs.clear();
      if (sh.mmap_ptr && sh.mmap_ptr != MAP_FAILED) { ::munmap(sh.mmap_ptr, sh.mmap_len); sh.mmap_ptr = nullptr; }
    }
    shards.clear();
  }
}

UnivEngineImpl& require_univ_engine(std::uint64_t handle) {
  std::lock_guard<std::mutex> lk(univ_mu());
  auto& map = univ_engines();
  auto it = map.find(handle);
  if (it == map.end()) {
    throw std::runtime_error("oxil-metal univ: invalid engine handle");
  }
  return *it->second;
}

void compile_univ_psos(UnivEngineImpl& eng) {
  auto& ctx = OxilContext::instance();
  const bool bf16_hw = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16_hw ? 32u : 31u;
  const std::string tag = bf16_hw ? "_bf16" : "_swbf16";
  auto gp = [&](const std::string& k, const std::string& s, const char* fn) {
    return ctx.get_pipeline(k + tag, s.c_str(), fn, lv);
  };
  const std::string ops_src = build_univ_ops_source(bf16_hw);
  eng.psos.embed = gp("univ_embed", ops_src, "univ_embed_tokens");
  eng.psos.rmsnorm = gp("univ_rmsnorm", ops_src, "univ_rmsnorm_or_res");
  eng.psos.post_res_prenorm = gp("univ_post_res_prenorm_v3", ops_src, "univ_post_res_and_prenorm");
  eng.psos.qk_prep = gp("univ_qk_prep_v4", ops_src, "univ_qk_prep_and_kv_write");
  eng.psos.gated_elem = gp("univ_gated_elem_v2", ops_src, "univ_gated_elem");
  eng.psos.tap_copy = gp("univ_tap_copy", ops_src, "univ_tap_copy");
  eng.psos.logits_f32 = gp("univ_logits_f32", ops_src, "univ_logits_to_f32");
  eng.psos.kv_path_commit = gp("univ_kv_path_commit_v1", ops_src, "univ_kv_path_commit");
  eng.psos.kv_path_commit_indirect = gp("univ_kv_path_commit_ind_v1", ops_src, "univ_kv_path_commit_indirect");

  const std::string attn_src = build_univ_attn_source(bf16_hw);
  eng.psos.attn_split = gp("univ_attn_split_v3", attn_src, "univ_flash_attn_split");
  eng.psos.attn_gqa_m1 = gp("univ_attn_gqa_m1_v9", attn_src, "univ_flash_attn_gqa_m1");
  eng.psos.attn_mma = gp("univ_attn_mma_v5", attn_src, "univ_flash_attn_mma");
  eng.psos.attn_prefill = gp("univ_attn_prefill_v5", attn_src, "univ_flash_attn_prefill_bq64");
  eng.psos.attn_prefill_bq32 = gp("univ_attn_prefill_bq32_v3", attn_src, "univ_flash_attn_prefill_bq32");
  eng.psos.attn_reduce = gp("univ_attn_reduce_v4", attn_src, "univ_flash_attn_reduce");
  eng.psos.attn_plan_splits = gp("univ_attn_plan_splits_v1", attn_src, "oxil_attn_plan_splits");
  eng.psos.attn_gqa_m1_indirect = gp("univ_attn_gqa_m1_ind_v1", attn_src, "univ_flash_attn_gqa_m1_indirect");
  eng.psos.attn_reduce_indirect = gp("univ_attn_reduce_ind_v1", attn_src, "oxil_attn_reduce_indirect");

  if (eng.dflash.enabled) {
    const std::string df_src = build_univ_dflash_source(bf16_hw);
    eng.psos.df_embed = gp("univ_df_embed", df_src, "oxil_dflash_embed_block");
    eng.psos.df_rmsnorm = gp("univ_df_rmsnorm", df_src, "oxil_rmsnorm_bf16");
    eng.psos.df_add = gp("univ_df_add", df_src, "oxil_add_bf16");
    eng.psos.df_conv = gp("univ_df_conv", df_src, "oxil_dflash_grouped_conv");
    eng.psos.df_ctx_scatter = gp("univ_df_ctx_scatter", df_src, "univ_df_ctx_kv_scatter");
    eng.psos.df_qk_prep = gp("univ_df_qk_prep", df_src, "univ_df_qk_prep");
    eng.psos.df_ring_attn = gp("univ_df_ring_attn", df_src, "univ_df_ring_attn");
    eng.psos.df_ring_attn_mma = gp("univ_df_ring_attn_mma_v3", df_src, "univ_df_ring_attn_mma");
    eng.psos.accept_tree_greedy = gp("univ_accept_tree_greedy_v1", df_src, "univ_accept_tree_greedy");
    eng.psos.accept_chain_sampled = gp("univ_accept_chain_sampled_v1", df_src, "univ_accept_chain_sampled");
    eng.psos.df_ahead_prep = gp("univ_df_ahead_prep_v1", df_src, "univ_df_ahead_prep");
    eng.psos.df_gather_taps = gp("univ_df_gather_taps_v1", df_src, "univ_df_gather_taps");
    eng.psos.df_gather_taps_indirect = gp("univ_df_gather_taps_ind_v1", df_src, "univ_df_gather_taps_indirect");
    eng.psos.df_ctx_kv_scatter_indirect = gp("univ_df_ctx_scatter_ind_v1", df_src, "univ_df_ctx_kv_scatter_indirect");
    eng.psos.df_embed_indirect = gp("univ_df_embed_ind_v1", df_src, "univ_df_embed_indirect");
    eng.psos.df_qk_prep_indirect = gp("univ_df_qk_prep_ind_v1", df_src, "univ_df_qk_prep_indirect");
    eng.psos.df_ring_attn_mma_indirect = gp("univ_df_ring_attn_mma_ind_v1", df_src, "univ_df_ring_attn_mma_indirect");
    if (eng.dflash.has_selector) {
      eng.psos.df_topk16_s1 = gp("univ_df_topk16_s1_v3", df_src, "univ_df_topk16_s1");
      eng.psos.df_topk16_s2 = gp("univ_df_topk16_s2_v3", df_src, "univ_df_topk16_s2");
      eng.psos.df_pair_scores = gp("univ_df_pair_scores_v2", df_src, "univ_df_pair_scores");
    }
  }
  univ_compile_ggml_embed_psos(eng);
  ctx.flush_binary_archive();
}

void UnivEngineImpl::ensure_attn_partials(std::uint32_t m, std::uint32_t splits, bool flat_target) {
  if (splits == 0u || (!flat_target && splits <= 1u)) return;
  if (attn_partial_out != nil && attn_partial_m != nil && attn_partial_l != nil) {
    if (flat_target) {
      const std::size_t need_po = std::size_t(m) * num_heads * splits * head_dim * 4u;
      const std::size_t need_ml = std::size_t(m) * num_heads * splits * 4u;
      if (attn_partial_out.length >= need_po && attn_partial_m.length >= need_ml) return;
    } else if (attn_partial_cap_m >= m && attn_partial_cap_splits >= splits) {
      return;
    }
  }
  drain_draft_ahead_locked();
  id<MTLDevice> dev = OxilContext::instance().device();
  std::size_t po_bytes = 0u, ml_bytes = 0u;
  if (flat_target) {
    const std::size_t need_po = ((std::size_t(m) * num_heads * splits * head_dim * 4u) + 255u) & ~std::size_t(255u);
    const std::size_t need_ml = ((std::size_t(m) * num_heads * splits * 4u) + 255u) & ~std::size_t(255u);
    po_bytes = std::max<std::size_t>(attn_partial_out ? attn_partial_out.length : 0u, need_po);
    ml_bytes = std::max<std::size_t>(attn_partial_m ? attn_partial_m.length : 0u, need_ml);
  } else {
    const std::uint32_t cm = std::max(m, std::max(attn_partial_cap_m, 16u));
    const std::uint32_t cs = std::max(splits, std::max(attn_partial_cap_splits, 8u));
    const std::size_t row_po = ((std::size_t(num_heads) * cs * head_dim * 4u) + 255u) & ~std::size_t(255u);
    const std::size_t row_ml = ((std::size_t(num_heads) * cs * 4u) + 255u) & ~std::size_t(255u);
    po_bytes = std::max<std::size_t>(attn_partial_out ? attn_partial_out.length : 0u, std::size_t(cm) * row_po);
    ml_bytes = std::max<std::size_t>(attn_partial_m ? attn_partial_m.length : 0u, std::size_t(cm) * row_ml);
    attn_partial_cap_m = cm;
    attn_partial_cap_splits = cs;
  }
  attn_partial_out = [dev newBufferWithLength:po_bytes options:MTLResourceStorageModePrivate];
  attn_partial_m = [dev newBufferWithLength:ml_bytes options:MTLResourceStorageModePrivate];
  attn_partial_l = [dev newBufferWithLength:ml_bytes options:MTLResourceStorageModePrivate];
  if (!attn_partial_out || !attn_partial_m || !attn_partial_l) {
    throw std::runtime_error("oxil-metal univ: attn_partial buffer allocation failed");
  }
  res_cache.clear();
}

void UnivEngineImpl::ensure_batch_lanes_buf(std::size_t bytes) {
  if (batch_lanes_buf != nil && batch_lanes_cap >= bytes) return;
  drain_draft_ahead_locked();
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t alloc_b = std::max<std::size_t>((bytes + 4095u) & ~std::size_t(4095u), 16384u);
  batch_lanes_buf = [dev newBufferWithLength:alloc_b options:MTLResourceStorageModeShared];
  if (!batch_lanes_buf) throw std::runtime_error("oxil-metal univ: batch_lanes_buf allocation failed");
  batch_lanes_cap = alloc_b;
  res_cache.clear();
}

void UnivEngineImpl::ensure_tok_buf(std::uint32_t m) {
  if (tok_ids_buf != nil && tok_ids_cap >= m) return;
  drain_draft_ahead_locked();
  id<MTLDevice> dev = OxilContext::instance().device();
  tok_ids_cap = std::max(m, 256u);
  tok_ids_buf = [dev newBufferWithLength:std::size_t(tok_ids_cap) * 4u options:MTLResourceStorageModeShared];
  res_cache.clear();
}

void UnivEngineImpl::ensure_tap_buf(std::uint32_t m) {
  if (!dflash.enabled || (dflash.tap_buf != nil && dflash.tap_cap >= m)) return;
  drain_draft_ahead_locked();
  dflash.tap_cap = std::max(m, 256u);
  const std::size_t bytes = std::size_t(dflash.tap_cap) * dflash.target_layer_ids.size() * std::size_t(hidden_size) * 2u;
  dflash.tap_buf = [OxilContext::instance().device() newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  res_cache.clear();
}

void UnivEngineImpl::ensure_logits_buf(std::uint32_t rows) {
  if (logits_bf16_buf != nil && logits_f32_buf != nil && logits_cap_rows >= rows) return;
  drain_draft_ahead_locked();
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::uint32_t cap = std::max(rows, std::max(logits_cap_rows, 16u));
  logits_bf16_buf = [dev newBufferWithLength:std::size_t(cap) * vocab_size * 2u options:MTLResourceStorageModePrivate];
  logits_f32_buf = [dev newBufferWithLength:std::size_t(cap) * vocab_size * 4u options:MTLResourceStorageModeShared];
  if (!logits_bf16_buf || !logits_f32_buf) throw std::runtime_error("oxil-metal univ: logits scratch allocation failed");
  logits_cap_rows = cap;
  res_cache.clear();
}

std::uint64_t oxil_metal_univ_create(const UnivInitDesc& desc, bool splash, rust::Str cache) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    auto eng = std::make_unique<UnivEngineImpl>();

    eng->hidden_size = desc.hidden_size; eng->intermediate_size = desc.intermediate_size;
    eng->vocab_size = desc.vocab_size; eng->num_layers = desc.num_layers;
    eng->num_heads = desc.num_heads; eng->num_kv_heads = desc.num_kv_heads;
    eng->head_dim = desc.head_dim; eng->rms_norm_eps = desc.rms_norm_eps;
    eng->post_norm_eps = desc.post_norm_eps; eng->attn_scale = desc.attn_scale;
    eng->qk_scale_factor = desc.qk_scale_factor; eng->embed_scale = desc.embed_scale;
    eng->output_multiplier = desc.output_multiplier; eng->final_logit_softcap = desc.final_logit_softcap;
    eng->norm_embed_weightless = desc.norm_embed_weightless;
    eng->layer_norms_zero_centered = desc.layer_norms_zero_centered;
    eng->final_norm_zero_centered = desc.final_norm_zero_centered;
    eng->qk_norm_mode = desc.qk_norm_mode; eng->use_gelu_tanh = desc.use_gelu_tanh;
    eng->interleaved_rope = desc.interleaved_rope;

    const std::vector<std::uint64_t> ref_bytes = compute_shard_ref_bytes(desc);
    const std::size_t n_shards = desc.shard_paths.size();
    UnivAlignedSlabAlloc slab;
    slab.meta.resize(n_shards);
    std::uint64_t total_shard_bytes = 0u;
    for (std::size_t i = 0u; i < n_shards; ++i) {
      const auto& p = desc.shard_paths[i];
      struct stat st{};
      if (::stat(std::string(p.data(), p.size()).c_str(), &st) == 0 && st.st_size > 0) {
        slab.meta[i].file_len = static_cast<std::size_t>(st.st_size);
        slab.meta[i].skip_nocopy = (ref_bytes[i] * 100ULL < std::uint64_t(slab.meta[i].file_len) * 60ULL);
        total_shard_bytes += slab.meta[i].skip_nocopy ? ref_bytes[i] : std::uint64_t(slab.meta[i].file_len);
      }
    }
    const std::uint64_t avail_ram = OxilContext::avail_ram_bytes();
    const std::uint64_t eff_ws = ctx.caps().recommended_working_set_bytes;
    std::uint64_t ram_cap = (avail_ram > 0ULL) ? avail_ram : eff_ws;
    // When simulating a smaller Mac via OXIL_MAX_WORKING_SET_MB (e.g. 16 GiB = 24 GB Mac),
    // bound `ram_cap` to ~1.125x `eff_ws` (~18 GiB available RAM after macOS wired memory on 24G)
    // so `min_nocopy_align` faithfully exercises 8B zero-copy mode!
    if (read_working_set_cap_mb_env() > 0ULL && eff_ws > 0ULL) {
      ram_cap = std::min(ram_cap, (eff_ws * 9ULL) / 8ULL);
    }
    bool has_sliding = false;
    for (const auto& ld : desc.layers) { if (ld.is_sliding) { has_sliding = true; break; } }
    // Default `kv_tq4 == true` (`desc.kv_mode >= 1`):
    // - Small all-full-attention models (256 MiB..8 GiB weights, e.g. Qwen3-4B/8B) with >= 4 GiB
    //   headroom keep lossless BF16 KV (`0`): avoids unrotated 4-bit KV drift on 36-layer dense
    //   models (including 16 GB Macs) while using < 1 GiB KV and running faster on decode & TTFT.
    // - Larger or hybrid SWA models (e.g. Muse-Glimmer-30B) use asymmetric `q4_gs32_zpf16` (`2`).
    // Explicit `OXIL_UNIV_KV_MODE=bf16|tq4|q4_asym` always overrides.
    const bool small_dense_bf16_ok =
        compute_small_dense_bf16_ok(has_sliding, total_shard_bytes, ram_cap);
    std::uint32_t resolved_kv = (desc.kv_mode == 0u || small_dense_bf16_ok) ? 0u : 2u;
    if (const char* env_kv = std::getenv("OXIL_UNIV_KV_MODE")) {
      if (std::strcmp(env_kv, "bf16") == 0 || std::strcmp(env_kv, "0") == 0) resolved_kv = 0u;
      else if (std::strcmp(env_kv, "tq4") == 0 || std::strcmp(env_kv, "1") == 0) resolved_kv = 1u;
      else if (std::strcmp(env_kv, "q4_asym") == 0 || std::strcmp(env_kv, "q4") == 0 ||
               std::strcmp(env_kv, "2") == 0) resolved_kv = 2u;
    }
    eng->kv_mode = resolved_kv;
    const bool advise_willneed =
        (ram_cap > (2ULL << 30)) && (total_shard_bytes + (2ULL << 30) <= ram_cap);

    eng->shards.reserve(n_shards);
    for (std::size_t i = 0u; i < n_shards; ++i) {
      if (ref_bytes[i] == 0ULL) { eng->shards.push_back(UnivShardMap{}); continue; }
      const auto& p = desc.shard_paths[i];
      std::size_t file_len = 0u;
      eng->shards.push_back(map_shard(
          std::string(p.data(), p.size()), dev,
          advise_willneed && !slab.meta[i].skip_nocopy, file_len));
      slab.meta[i].file_len = file_len;
      slab.meta[i].skip_nocopy = (file_len > 0u) && (ref_bytes[i] * 100ULL < std::uint64_t(file_len) * 60ULL);
    }

    slab.min_nocopy_align =
        compute_min_nocopy_align(advise_willneed, total_shard_bytes, ram_cap, eff_ws);
    eng->min_nocopy_align = slab.min_nocopy_align;
    auto mark_fp8_shard = [&](const UnivLinearDesc& ld) {
      if (ld.present && ld.weight_format == 1u && ld.w_shard < slab.meta.size()) {
        slab.meta[ld.w_shard].skip_nocopy = true;
      }
    };
    mark_fp8_shard(desc.embed_tokens); mark_fp8_shard(desc.lm_head);
    for (const auto& ld : desc.layers) {
      mark_fp8_shard(ld.q_proj); mark_fp8_shard(ld.k_proj); mark_fp8_shard(ld.v_proj);
      mark_fp8_shard(ld.o_proj); mark_fp8_shard(ld.attn_gate_proj);
      mark_fp8_shard(ld.gate_proj); mark_fp8_shard(ld.up_proj); mark_fp8_shard(ld.down_proj);
    }
    eng->embed_tokens = map_linear(*eng, eng->shards, slab, dev, desc.embed_tokens);
    eng->final_norm = map_norm(eng->shards, slab, dev, desc.final_norm, desc.hidden_size);
    eng->lm_head = map_linear(*eng, eng->shards, slab, dev, desc.lm_head);

    eng->layers.reserve(desc.layers.size());
    for (const auto& ld : desc.layers) {
      UnivGpuLayer gl;
      gl.input_norm = map_norm(eng->shards, slab, dev, ld.input_norm, desc.hidden_size);
      gl.post_attn_norm = map_norm(eng->shards, slab, dev, ld.post_attn_norm, desc.hidden_size);
      gl.pre_ffn_norm = map_norm(eng->shards, slab, dev, ld.pre_ffn_norm, desc.hidden_size);
      gl.post_ffn_norm = map_norm(eng->shards, slab, dev, ld.post_ffn_norm, desc.hidden_size);
      gl.q_proj = map_linear(*eng, eng->shards, slab, dev, ld.q_proj); gl.k_proj = map_linear(*eng, eng->shards, slab, dev, ld.k_proj);
      gl.v_proj = map_linear(*eng, eng->shards, slab, dev, ld.v_proj); gl.o_proj = map_linear(*eng, eng->shards, slab, dev, ld.o_proj);
      gl.attn_gate_proj = map_linear(*eng, eng->shards, slab, dev, ld.attn_gate_proj);
      gl.q_norm = map_norm(eng->shards, slab, dev, ld.q_norm, desc.head_dim);
      gl.k_norm = map_norm(eng->shards, slab, dev, ld.k_norm, desc.head_dim);
      gl.gate_proj = map_linear(*eng, eng->shards, slab, dev, ld.gate_proj);
      gl.up_proj = map_linear(*eng, eng->shards, slab, dev, ld.up_proj);
      gl.down_proj = map_linear(*eng, eng->shards, slab, dev, ld.down_proj);
      gl.rope_theta = ld.rope_theta; gl.sliding_window = ld.sliding_window;
      gl.is_sliding = ld.is_sliding; gl.has_rope = ld.has_rope;
      if (gl.is_sliding) eng->has_sliding_layers = true;
      eng->layers.push_back(gl);
    }

    if (desc.dflash.enabled) {
      auto& df = eng->dflash; const auto& d = desc.dflash;
      // If DFlash2 linear weights are dense BF16/F16 and auto-quant is enabled, mark their shard
      // skip_nocopy so only the quantized Q8/Q4 weights + small norms/codebooks stay pinned and
      // the large BF16 shard unmaps.
      if (univ_dflash_auto_quant_enabled() && d.fc.present && d.fc.bits == 0u &&
          d.fc.w_shard < slab.meta.size()) {
        slab.meta[d.fc.w_shard].skip_nocopy = true;
      }
      auto map_df_linear = [&](const UnivLinearDesc& ld) -> UnivGpuLinear {
        UnivGpuLinear q{};
        if (try_quantize_univ_dflash_linear(eng->shards, dev, ld, q)) return q;
        return map_linear(*eng, eng->shards, slab, dev, ld);
      };
      df.enabled = true; df.num_layers = d.num_layers; df.n_q = d.n_q; df.n_kv = d.n_kv;
      df.head_dim = d.head_dim; df.hidden_size = d.hidden_size; df.inter_size = d.inter_size;
      df.block_size = d.block_size; df.mask_token_id = d.mask_token_id; df.max_ctx = d.max_ctx;
      df.conv_taps = d.conv_taps; df.conv_group_size = d.conv_group_size;
      df.rope_theta = d.rope_theta; df.rms_eps = d.rms_eps;
      df.target_layer_ids.assign(d.target_layer_ids.begin(), d.target_layer_ids.end());
      df.fc = map_df_linear(d.fc);
      df.hidden_norm = map_norm(eng->shards, slab, dev, d.hidden_norm, d.hidden_size);
      df.final_norm = map_norm(eng->shards, slab, dev, d.final_norm, d.hidden_size);
      if (d.selector_hidden_proj.present && d.selector_pred_cb.present &&
          d.selector_succ_cb.present && d.selector_rank > 0u && d.selector_top_k == 16u) {
        df.has_selector = true; df.selector_rank = d.selector_rank; df.selector_top_k = d.selector_top_k;
        df.selector_hidden_proj = map_df_linear(d.selector_hidden_proj);
        const std::uint64_t cb_b = std::uint64_t(eng->vocab_size) * std::uint64_t(d.selector_rank) * 2ULL;
        df.selector_pred_cb = slice_shard(eng->shards, slab, dev, d.selector_pred_cb.shard, d.selector_pred_cb.off, cb_b);
        df.selector_succ_cb = slice_shard(eng->shards, slab, dev, d.selector_succ_cb.shard, d.selector_succ_cb.off, cb_b);
        df.selector_cb_is_f16 = d.selector_pred_cb.is_f16;
      }
      df.layers.reserve(d.layers.size());
      for (const auto& l : d.layers) {
        UnivDfGpuLayer gl;
        gl.input_norm = map_norm(eng->shards, slab, dev, l.input_norm, d.hidden_size);
        gl.post_attn_norm = map_norm(eng->shards, slab, dev, l.post_attn_norm, d.hidden_size);
        gl.q_proj = map_df_linear(l.q_proj); gl.k_proj = map_df_linear(l.k_proj);
        gl.v_proj = map_df_linear(l.v_proj); gl.o_proj = map_df_linear(l.o_proj);
        gl.q_norm = map_norm(eng->shards, slab, dev, l.q_norm, d.head_dim);
        gl.k_norm = map_norm(eng->shards, slab, dev, l.k_norm, d.head_dim);
        gl.gate_proj = map_df_linear(l.gate_proj);
        gl.up_proj = map_df_linear(l.up_proj);
        gl.down_proj = map_df_linear(l.down_proj);
        if (l.attn_conv_base.present && l.attn_conv_proj.present) {
          gl.has_attn_conv = true;
          unpack_conv_base_to_f32(eng->shards, slab, dev, l.attn_conv_base, d.conv_taps, d.hidden_size, gl.attn_conv_base_s0, gl.attn_conv_base_s1);
          gl.attn_conv_proj = map_df_linear(l.attn_conv_proj);
        }
        if (l.mlp_conv_base.present && l.mlp_conv_proj.present) {
          gl.has_mlp_conv = true;
          unpack_conv_base_to_f32(eng->shards, slab, dev, l.mlp_conv_base, d.conv_taps, d.hidden_size, gl.mlp_conv_base_s0, gl.mlp_conv_base_s1);
          gl.mlp_conv_proj = map_df_linear(l.mlp_conv_proj);
        }
        df.layers.push_back(gl);
      }
    }

    for (auto& sh : eng->shards) {
      bool any_win = false;
      for (id<MTLBuffer> wb : sh.windows) { if (wb != nil) { any_win = true; break; } }
      if (!any_win && sh.mmap_ptr && sh.mmap_ptr != MAP_FAILED) {
        ::madvise(sh.mmap_ptr, sh.mmap_len, MADV_DONTNEED);
        ::munmap(sh.mmap_ptr, sh.mmap_len);
        sh.mmap_ptr = nullptr; sh.mmap_len = 0u; sh.windows.clear();
      }
    }

    ctx.commit_weight_residency();
    const std::uint64_t arena_bytes =
        (ctx.caps().recommended_working_set_bytes <= (14ULL << 30)) ? (128ULL << 20) : (256ULL << 20);
    // Account for actual KV cache + DFlash2 tail arena / context ring / taps attached to Metal 4
    // residency sets (Issue #74: prevents 24 GB M4 Pro Glimmer+DFlash2 from silently overflowing
    // `recommendedMaxWorkingSetSize` and emitting 0.3 ms aborted CBs / 1-token U+FFFD).
    std::uint64_t df_ring_bytes = 0ULL;
    if (eng->dflash.enabled) {
      df_ring_bytes = std::uint64_t(eng->dflash.num_layers) * 2ULL *
          std::uint64_t(eng->dflash.n_kv) * std::uint64_t(eng->dflash.max_ctx) *
          std::uint64_t(eng->dflash.head_dim) * 2ULL;
    }
    std::uint64_t kv_floor_bytes = 0ULL;
    for (const auto& ly : eng->layers) {
      const std::uint64_t cap_toks = ly.is_sliding
          ? std::max<std::uint64_t>(1024ULL, std::uint64_t(ly.sliding_window) + eng->sliding_slack)
          : 4096ULL;
      const std::uint64_t head_b = (eng->kv_mode == 0u || (ly.is_sliding && eng->kv_mode == 1u))
          ? (std::uint64_t(eng->head_dim) * 2ULL)
          : ((std::uint64_t(eng->head_dim) / 2ULL) + (std::uint64_t(eng->head_dim) / 32ULL) * 4ULL);
      kv_floor_bytes += 2ULL * std::uint64_t(eng->num_kv_heads) * cap_toks * head_b;
    }
    const std::uint64_t extra_transient_bytes = estimate_universal_runtime_residency_bytes(
        eng->dflash.enabled, df_ring_bytes, kv_floor_bytes);
    OxilMemoryPolicyInput adm_in{};
    adm_in.hw_working_set_bytes = ctx.hw_working_set_bytes();
    adm_in.total_ram_bytes = ram_cap;
    adm_in.cap_working_set_mb = read_working_set_cap_mb_env();
    adm_in.apple_family = ctx.caps().apple_family;
    adm_in.has_metal4_nax = ctx.caps().has_metal4_nax;
    adm_in.allow_over_ws = read_allow_over_ws_env();
    const Metal4AdmissionResult adm = decide_universal_metal4(
        ctx.caps().has_metal4_queue,
        ctx.caps().has_residency_set,
        ctx.weight_residency_capped(),
        ctx.resident_weight_bytes(),
        arena_bytes,
        adm_in,
        extra_transient_bytes);
    eng->prefer_metal4 = adm.use_metal4;
    eng->metal4_fallback_reason = adm.fallback_reason;
    if (ctx.caps().has_metal4_queue && !eng->prefer_metal4) {
      std::fprintf(stderr,
          "[oxil-metal] warn: Universal Metal 4 -> Metal 3 fallback (%s: %.2f GiB required > %.2f GiB working set)\n",
          adm.fallback_reason,
          double(adm.required_bytes) / double(1ULL << 30),
          double(adm.budget_bytes) / double(1ULL << 30));
    }
    eng->stream = std::make_unique<OxilCommandStream>(eng->prefer_metal4, true);

    eng->arena = std::make_unique<OxilArena>(dev, arena_bytes, 64ULL << 10);
    if (eng->dflash.enabled) {
      eng->stream_tail = std::make_unique<OxilCommandStream>(eng->prefer_metal4, true);
      eng->tail_arena = std::make_unique<OxilArena>(dev, 32ULL << 20, 16ULL << 10);
      const std::size_t ah_bytes =
          std::size_t(std::max(eng->dflash.block_size, 16u)) * std::size_t(eng->dflash.hidden_size) * 2u;
      eng->dflash.ahead_hidden_buf = [dev newBufferWithLength:ah_bytes options:MTLResourceStorageModePrivate];
      eng->dflash.ahead_state_buf = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
      eng->dflash.accept_res_buf = [dev newBufferWithLength:256u options:MTLResourceStorageModeShared];
      if (!eng->dflash.ahead_hidden_buf || !eng->dflash.ahead_state_buf || !eng->dflash.accept_res_buf) {
        throw std::runtime_error("oxil-metal univ: draft_ahead buffer allocation failed");
      }
    }
    eng->ensure_logits_buf(16u);
    eng->ensure_attn_partials(32u, 16u);
    eng->slots.emplace(0u, eng->alloc_slot(0u, 256u, eng->dflash.enabled));
    eng->active_slot_id = 0u;
    eng->next_slot_id = 1u;
    eng->ensure_tok_buf(512u);
    if (eng->dflash.enabled) eng->ensure_tap_buf(512u);
    compile_univ_psos(*eng);
    warmup_univ_engine(*eng);
    if (splash) eng->calibrate_splash(desc, std::string(cache.data(), cache.size()));

    std::lock_guard<std::mutex> lk(univ_mu());
    const std::uint64_t id = g_univ_next++;
    univ_engines().emplace(id, std::move(eng));
    return id;
  }
}

void oxil_metal_univ_destroy(std::uint64_t handle) {
  try {
    std::unique_ptr<UnivEngineImpl> doomed;
    bool clear_res = false;
    {
      std::lock_guard<std::mutex> lk(univ_mu());
      auto& map = univ_engines();
      auto it = map.find(handle);
      if (it != map.end()) {
        doomed = std::move(it->second);
        map.erase(it);
        clear_res = map.empty();
      }
    }
    if (doomed) {
      std::lock_guard<std::mutex> elk(doomed->mu);
      doomed->drain_draft_ahead_locked();
      doomed->stream.reset();
    }
    if (doomed && clear_res) OxilContext::instance().clear_weight_residency();
  } catch (...) {}
}

void oxil_metal_univ_reset(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  eng.drain_draft_ahead_locked();
  eng.reset_slot_locked(eng.active_slot(), false);
}
void oxil_metal_univ_truncate(std::uint64_t handle, std::uint32_t keep_pos) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  eng.drain_draft_ahead_locked();
  eng.truncate_slot_locked(eng.active_slot(), keep_pos);
}
std::uint32_t oxil_metal_univ_kv_pos(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.active_slot().kv_pos;
}
std::uint64_t oxil_metal_univ_kv_bytes(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.total_kv_bytes_locked();
}
std::uint32_t oxil_metal_univ_kv_mode(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.kv_mode;
}
bool oxil_metal_univ_using_metal4(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.stream && eng.stream->using_metal4();
}
rust::String oxil_metal_univ_m4_fallback_reason(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return rust::String(eng.metal4_fallback_reason);
}
std::uint32_t oxil_metal_univ_min_nocopy_align(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  return eng.min_nocopy_align;
}
void oxil_metal_univ_vocab_observe(
    std::uint64_t handle, rust::Slice<const std::uint32_t> token_ids) {
  auto& eng = require_univ_engine(handle); std::lock_guard<std::mutex> lk(eng.mu);
  auto& win = eng.active_slot().vocab_win;
  const std::size_t n = token_ids.size();
  const std::size_t start = (n > 64u) ? (n - 64u) : 0u;
  for (std::size_t i = start; i < n; ++i) win.observe(token_ids[i]);
}

}  // namespace oxil::metal
