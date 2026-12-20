#include "oxil_univ.hpp"
#include "oxil_univ_runtime.hpp"

#include "oxil-metal/src/ffi_univ.rs.h"
#include "shaders/univ_attn.hpp"
#include "shaders/univ_dflash.hpp"
#include "shaders/univ_ops.hpp"

#include <algorithm>
#include <cmath>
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

std::mutex g_univ_mu;
std::unordered_map<std::uint64_t, std::unique_ptr<UnivEngineImpl>> g_univ_engines;
std::uint64_t g_univ_next = 1u;

inline std::size_t align_page(std::size_t n) {
  constexpr std::size_t kPage = 16384u;
  return (n + kPage - 1u) & ~(kPage - 1u);
}

UnivShardMap map_shard(const std::string& path, id<MTLDevice> dev) {
  UnivShardMap sm;
  int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("oxil-metal univ: cannot open shard " + path);
  struct stat st{};
  if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
    ::close(fd);
    throw std::runtime_error("oxil-metal univ: invalid shard size " + path);
  }
  sm.mmap_len = static_cast<std::size_t>(st.st_size);
  void* ptr = ::mmap(nullptr, sm.mmap_len, PROT_READ, MAP_PRIVATE, fd, 0);
  ::close(fd);
  if (ptr == MAP_FAILED) throw std::runtime_error("oxil-metal univ: mmap failed " + path);
  ::madvise(ptr, sm.mmap_len, MADV_WILLNEED);
  sm.mmap_ptr = ptr;

  const std::size_t n_wins = (sm.mmap_len + kWinBytes - 1u) / kWinBytes;
  sm.windows.reserve(n_wins);
  for (std::size_t w = 0u; w < n_wins; ++w) {
    const std::size_t off = w * kWinBytes;
    const std::size_t raw_len = std::min(kWinBytes, sm.mmap_len - off);
    const std::size_t len = align_page(raw_len);
    id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:static_cast<char*>(ptr) + off
                                               length:len
                                              options:MTLResourceStorageModeShared
                                          deallocator:nil];
    if (!buf) {
      buf = [dev newBufferWithBytes:static_cast<char*>(ptr) + off
                             length:raw_len
                            options:MTLResourceStorageModeShared];
    }
    if (!buf) throw std::runtime_error("oxil-metal univ: MTLBuffer creation failed for " + path);
    OxilContext::instance().pin_weight_buffer(buf);
    sm.windows.push_back(buf);
  }
  return sm;
}

BufRef slice_shard(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    std::uint32_t shard_idx,
    std::uint64_t off,
    std::uint64_t nbytes) {
  if (nbytes == 0u || shard_idx >= shards.size()) return BufRef{};
  UnivShardMap& sm = shards[shard_idx];
  if (off + nbytes > sm.mmap_len) {
    throw std::runtime_error("oxil-metal univ: tensor slice exceeds shard length");
  }
  const std::size_t win_idx = static_cast<std::size_t>(off / kWinBytes);
  const std::size_t win_off = static_cast<std::size_t>(off % kWinBytes);
  const std::size_t win_rem = sm.windows[win_idx].length - win_off;
  if (nbytes <= win_rem && (win_off % 16u) == 0u) {
    return OxilArena::wrap(sm.windows[win_idx], win_off, nbytes);
  }
  // Tensor straddles a 128 MiB window boundary or is unaligned: copy once into an owned shared buffer.
  id<MTLBuffer> copy = [dev newBufferWithBytes:static_cast<const char*>(sm.mmap_ptr) + off
                                        length:static_cast<NSUInteger>(nbytes)
                                       options:MTLResourceStorageModeShared];
  if (!copy) throw std::runtime_error("oxil-metal univ: straddle buffer allocation failed");
  OxilContext::instance().pin_weight_buffer(copy);
  sm.straddle_bufs.push_back(copy);
  return OxilArena::wrap(copy, 0u, nbytes);
}

UnivGpuLinear map_linear(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivLinearDesc& d) {
  UnivGpuLinear out;
  out.present = d.present;
  if (!d.present) return out;
  out.rows = d.rows;
  out.cols = d.cols;
  out.bits = d.bits;
  out.gs = d.gs;
  out.is_f16 = d.is_f16;
  if (d.bits == 0u) {
    const std::uint64_t wb = std::uint64_t(d.rows) * std::uint64_t(d.cols) * 2ULL;
    out.w = slice_shard(shards, dev, d.w_shard, d.w_off, wb);
  } else {
    const std::uint64_t wb = std::uint64_t(d.rows) * (std::uint64_t(d.cols) * d.bits / 8ULL);
    const std::uint64_t sb = std::uint64_t(d.rows) * std::uint64_t(d.cols / d.gs) * 2ULL;
    out.w = slice_shard(shards, dev, d.w_shard, d.w_off, wb);
    out.s = slice_shard(shards, dev, d.s_shard, d.s_off, sb);
    out.b = slice_shard(shards, dev, d.b_shard, d.b_off, sb);
  }
  return out;
}

UnivGpuNorm map_norm(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivBufDesc& d,
    std::uint32_t elems) {
  UnivGpuNorm out;
  out.present = d.present;
  out.is_f16 = d.is_f16;
  if (!d.present) return out;
  out.buf = slice_shard(shards, dev, d.shard, d.off, std::uint64_t(elems) * 2ULL);
  return out;
}

void unpack_conv_base_to_f32(
    const std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivBufDesc& d,
    std::uint32_t taps,
    std::uint32_t H,
    __strong id<MTLBuffer>& out_s0,
    __strong id<MTLBuffer>& out_s1) {
  const std::size_t side_elems = std::size_t(taps) * std::size_t(H);
  const std::size_t total_bytes = 2u * side_elems * 2u;
  const UnivShardMap& sm = shards[d.shard];
  if (d.off + total_bytes > sm.mmap_len) {
    throw std::runtime_error("oxil-metal univ: conv base_kernel slice out of bounds");
  }
  const auto* raw = reinterpret_cast<const std::uint16_t*>(
      static_cast<const char*>(sm.mmap_ptr) + d.off);
  std::vector<float> s0(side_elems);
  std::vector<float> s1(side_elems);
  auto cvt = [f16 = d.is_f16](std::uint16_t u) -> float {
    if (!f16) {
      std::uint32_t bits = std::uint32_t(u) << 16u;
      float f = 0.0f;
      std::memcpy(&f, &bits, 4);
      return f;
    }
    const __fp16 h = *reinterpret_cast<const __fp16*>(&u);
    return static_cast<float>(h);
  };
  for (std::size_t i = 0u; i < side_elems; ++i) {
    s0[i] = cvt(raw[i]);
    s1[i] = cvt(raw[side_elems + i]);
  }
  out_s0 = [dev newBufferWithBytes:s0.data()
                            length:side_elems * sizeof(float)
                           options:MTLResourceStorageModeShared];
  out_s1 = [dev newBufferWithBytes:s1.data()
                            length:side_elems * sizeof(float)
                           options:MTLResourceStorageModeShared];
  OxilContext::instance().pin_weight_buffer(out_s0);
  OxilContext::instance().pin_weight_buffer(out_s1);
}

}  // namespace

UnivEngineImpl::~UnivEngineImpl() {
  @autoreleasepool {
    stream.reset();
    res_cache.clear();
    arena.reset();
    kv_caches.clear();
    dflash.layers.clear();
    dflash.tap_buf = nil;
    attn_partial_out = nil;
    attn_partial_m = nil;
    attn_partial_l = nil;
    tok_ids_buf = nil;
    logits_bf16_buf = nil;
    logits_f32_buf = nil;
    owned_bufs.clear();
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

UnivEngineImpl& require_univ_engine(std::uint64_t handle) {
  std::lock_guard<std::mutex> lk(g_univ_mu);
  auto it = g_univ_engines.find(handle);
  if (it == g_univ_engines.end()) {
    throw std::runtime_error("oxil-metal univ: invalid engine handle");
  }
  return *it->second;
}

void compile_univ_psos(UnivEngineImpl& eng) {
  auto& ctx = OxilContext::instance();
  const bool bf16_hw = ctx.caps().has_metal32_bfloat;
  const std::uint32_t lv = bf16_hw ? 32u : 31u;
  const std::string tag = bf16_hw ? "_bf16" : "_swbf16";

  const std::string ops_src = build_univ_ops_source(bf16_hw);
  eng.psos.embed = ctx.get_pipeline("univ_embed" + tag, ops_src.c_str(), "univ_embed_tokens", lv);
  eng.psos.rmsnorm = ctx.get_pipeline("univ_rmsnorm" + tag, ops_src.c_str(), "univ_rmsnorm_or_res", lv);
  eng.psos.post_res_prenorm =
      ctx.get_pipeline("univ_post_res_prenorm" + tag, ops_src.c_str(), "univ_post_res_and_prenorm", lv);
  eng.psos.qk_prep = ctx.get_pipeline("univ_qk_prep" + tag, ops_src.c_str(), "univ_qk_prep_and_kv_write", lv);
  eng.psos.gated_elem = ctx.get_pipeline("univ_gated_elem" + tag, ops_src.c_str(), "univ_gated_elem", lv);
  eng.psos.tap_copy = ctx.get_pipeline("univ_tap_copy" + tag, ops_src.c_str(), "univ_tap_copy", lv);
  eng.psos.logits_f32 = ctx.get_pipeline("univ_logits_f32" + tag, ops_src.c_str(), "univ_logits_to_f32", lv);

  const std::string attn_src = build_univ_attn_source(bf16_hw);
  eng.psos.attn_split = ctx.get_pipeline("univ_attn_split" + tag, attn_src.c_str(), "univ_flash_attn_split", lv);
  eng.psos.attn_gqa_m1 = ctx.get_pipeline("univ_attn_gqa_m1" + tag, attn_src.c_str(), "univ_flash_attn_gqa_m1", lv);
  eng.psos.attn_mma = ctx.get_pipeline("univ_attn_mma" + tag, attn_src.c_str(), "univ_flash_attn_mma", lv);
  eng.psos.attn_prefill = ctx.get_pipeline("univ_attn_prefill" + tag, attn_src.c_str(), "univ_flash_attn_prefill_bq64", lv);
  eng.psos.attn_reduce = ctx.get_pipeline("univ_attn_reduce" + tag, attn_src.c_str(), "univ_flash_attn_reduce", lv);

  if (eng.dflash.enabled) {
    const std::string df_src = build_univ_dflash_source(bf16_hw);
    eng.psos.df_embed = ctx.get_pipeline("univ_df_embed" + tag, df_src.c_str(), "oxil_dflash_embed_block", lv);
    eng.psos.df_rmsnorm = ctx.get_pipeline("univ_df_rmsnorm" + tag, df_src.c_str(), "oxil_rmsnorm_bf16", lv);
    eng.psos.df_add = ctx.get_pipeline("univ_df_add" + tag, df_src.c_str(), "oxil_add_bf16", lv);
    eng.psos.df_conv = ctx.get_pipeline("univ_df_conv" + tag, df_src.c_str(), "oxil_dflash_grouped_conv", lv);
    eng.psos.df_ctx_scatter = ctx.get_pipeline("univ_df_ctx_scatter" + tag, df_src.c_str(), "univ_df_ctx_kv_scatter", lv);
    eng.psos.df_qk_prep = ctx.get_pipeline("univ_df_qk_prep" + tag, df_src.c_str(), "univ_df_qk_prep", lv);
    eng.psos.df_ring_attn = ctx.get_pipeline("univ_df_ring_attn" + tag, df_src.c_str(), "univ_df_ring_attn", lv);
    eng.psos.df_ring_attn_mma = ctx.get_pipeline("univ_df_ring_attn_mma" + tag, df_src.c_str(), "univ_df_ring_attn_mma", lv);
    if (eng.dflash.has_selector) {
      eng.psos.df_topk16_s1 = ctx.get_pipeline("univ_df_topk16_s1" + tag, df_src.c_str(), "univ_df_topk16_s1", lv);
      eng.psos.df_topk16_s2 = ctx.get_pipeline("univ_df_topk16_s2" + tag, df_src.c_str(), "univ_df_topk16_s2", lv);
      eng.psos.df_pair_scores = ctx.get_pipeline("univ_df_pair_scores" + tag, df_src.c_str(), "univ_df_pair_scores", lv);
    }
  }
  ctx.flush_binary_archive();
}

void UnivEngineImpl::ensure_kv_capacity(std::uint32_t needed_pos) {
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::size_t n_blks = head_dim >> 5u;
  const std::size_t kv_head_bytes =
      (kv_mode == 0u) ? (std::size_t(head_dim) * 2u) : ((head_dim >> 1u) + n_blks * 2u);
  bool grew = false;
  for (std::uint32_t li = 0u; li < num_layers; ++li) {
    auto& kv = kv_caches[li];
    const auto& ly = layers[li];
    const std::uint32_t req = ly.is_sliding ? (ly.sliding_window + sliding_slack) : needed_pos;
    if (kv.cap >= req && kv.k_buf != nil) continue;
    std::uint32_t new_cap = kv.cap == 0u ? 4096u : kv.cap;
    if (ly.is_sliding) {
      new_cap = 1024u;
      while (new_cap < req) new_cap <<= 1u;
    } else {
      while (new_cap < req) {
        new_cap = (new_cap < 65536u) ? (new_cap * 2u) : (new_cap + 65536u);
      }
    }
    const std::size_t new_bytes = std::size_t(num_kv_heads) * std::size_t(new_cap) * kv_head_bytes;
    id<MTLBuffer> nk = [dev newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> nv = [dev newBufferWithLength:new_bytes options:MTLResourceStorageModeShared];
    if (!nk || !nv) throw std::runtime_error("oxil-metal univ: KV cache allocation failed");
    if (kv.k_buf != nil && kv.cap > 0u && !ly.is_sliding) {
      const std::size_t old_stride = std::size_t(kv.cap) * kv_head_bytes;
      const std::size_t new_stride = std::size_t(new_cap) * kv_head_bytes;
      const std::size_t copy_bytes = std::size_t(std::min(kv.cap, kv_pos)) * kv_head_bytes;
      for (std::uint32_t h = 0u; h < num_kv_heads; ++h) {
        std::memcpy(
            static_cast<char*>(nk.contents) + h * new_stride,
            static_cast<const char*>(kv.k_buf.contents) + h * old_stride,
            copy_bytes);
        std::memcpy(
            static_cast<char*>(nv.contents) + h * new_stride,
            static_cast<const char*>(kv.v_buf.contents) + h * old_stride,
            copy_bytes);
      }
    }
    kv.k_buf = nk;
    kv.v_buf = nv;
    kv.cap = new_cap;
    kv.is_sliding = ly.is_sliding;
    grew = true;
  }
  if (grew) res_cache.clear();
}

void UnivEngineImpl::ensure_attn_partials(std::uint32_t m, std::uint32_t splits) {
  if (splits <= 1u) return;
  if (attn_partial_out != nil && attn_partial_cap_m >= m && attn_partial_cap_splits >= splits) {
    return;
  }
  id<MTLDevice> dev = OxilContext::instance().device();
  const std::uint32_t cm = std::max(m, std::max(attn_partial_cap_m, 16u));
  const std::uint32_t cs = std::max(splits, std::max(attn_partial_cap_splits, 32u));
  const std::size_t slots = std::size_t(cm) * std::size_t(num_heads) * std::size_t(cs);
  attn_partial_out = [dev newBufferWithLength:slots * std::size_t(head_dim) * 4u
                                      options:MTLResourceStorageModePrivate];
  attn_partial_m = [dev newBufferWithLength:slots * 4u options:MTLResourceStorageModePrivate];
  attn_partial_l = [dev newBufferWithLength:slots * 4u options:MTLResourceStorageModePrivate];
  attn_partial_cap_m = cm;
  attn_partial_cap_splits = cs;
  res_cache.clear();
}

void UnivEngineImpl::ensure_tok_buf(std::uint32_t m) {
  if (tok_ids_buf != nil && tok_ids_cap >= m) return;
  id<MTLDevice> dev = OxilContext::instance().device();
  tok_ids_cap = std::max(m, 256u);
  tok_ids_buf = [dev newBufferWithLength:std::size_t(tok_ids_cap) * 4u
                                 options:MTLResourceStorageModeShared];
  res_cache.clear();
}

void UnivEngineImpl::ensure_tap_buf(std::uint32_t m) {
  if (!dflash.enabled) return;
  if (dflash.tap_buf != nil && dflash.tap_cap >= m) return;
  id<MTLDevice> dev = OxilContext::instance().device();
  dflash.tap_cap = std::max(m, 256u);
  const std::size_t bytes =
      std::size_t(dflash.tap_cap) * dflash.target_layer_ids.size() * std::size_t(hidden_size) * 2u;
  dflash.tap_buf = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  res_cache.clear();
}

void UnivEngineImpl::attach_residency(bool include_dflash) {
  (void)include_dflash;
  std::vector<id<MTLBuffer>> stable;
  stable.reserve(kv_caches.size() * 2u + 32u);
  stable.push_back(arena->private_buf());
  stable.push_back(arena->shared_buf());
  stream->collect_internal_buffers(stable);
  if (tok_ids_buf) stable.push_back(tok_ids_buf);
  if (logits_bf16_buf) stable.push_back(logits_bf16_buf);
  if (logits_f32_buf) stable.push_back(logits_f32_buf);
  if (attn_partial_out) stable.push_back(attn_partial_out);
  if (attn_partial_m) stable.push_back(attn_partial_m);
  if (attn_partial_l) stable.push_back(attn_partial_l);
  for (const auto& kv : kv_caches) {
    if (kv.k_buf) stable.push_back(kv.k_buf);
    if (kv.v_buf) stable.push_back(kv.v_buf);
  }
  if (dflash.enabled) {
    if (dflash.tap_buf) stable.push_back(dflash.tap_buf);
    for (const auto& ly : dflash.layers) {
      if (ly.ring_k) stable.push_back(ly.ring_k);
      if (ly.ring_v) stable.push_back(ly.ring_v);
    }
  }
  std::vector<id<MTLBuffer>> step;
  res_cache.attach(*stream, nullptr, stable, step, "oxil.univ");
}

std::uint64_t oxil_metal_univ_create(const UnivInitDesc& desc) {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    auto eng = std::make_unique<UnivEngineImpl>();

    eng->hidden_size = desc.hidden_size;
    eng->intermediate_size = desc.intermediate_size;
    eng->vocab_size = desc.vocab_size;
    eng->num_layers = desc.num_layers;
    eng->num_heads = desc.num_heads;
    eng->num_kv_heads = desc.num_kv_heads;
    eng->head_dim = desc.head_dim;
    eng->rms_norm_eps = desc.rms_norm_eps;
    eng->post_norm_eps = desc.post_norm_eps;
    eng->attn_scale = desc.attn_scale;
    eng->qk_scale_factor = desc.qk_scale_factor;
    eng->embed_scale = desc.embed_scale;
    eng->output_multiplier = desc.output_multiplier;
    eng->final_logit_softcap = desc.final_logit_softcap;
    eng->norm_embed_weightless = desc.norm_embed_weightless;
    eng->layer_norms_zero_centered = desc.layer_norms_zero_centered;
    eng->final_norm_zero_centered = desc.final_norm_zero_centered;
    eng->qk_norm_mode = desc.qk_norm_mode;
    eng->use_gelu_tanh = desc.use_gelu_tanh;
    eng->kv_mode = desc.kv_mode;

    eng->shards.reserve(desc.shard_paths.size());
    for (const auto& p : desc.shard_paths) {
      eng->shards.push_back(map_shard(std::string(p.data(), p.size()), dev));
    }

    eng->embed_tokens = map_linear(eng->shards, dev, desc.embed_tokens);
    eng->final_norm = map_norm(eng->shards, dev, desc.final_norm, desc.hidden_size);
    eng->lm_head = map_linear(eng->shards, dev, desc.lm_head);

    eng->layers.reserve(desc.layers.size());
    for (const auto& ld : desc.layers) {
      UnivGpuLayer gl;
      gl.input_norm = map_norm(eng->shards, dev, ld.input_norm, desc.hidden_size);
      gl.post_attn_norm = map_norm(eng->shards, dev, ld.post_attn_norm, desc.hidden_size);
      gl.pre_ffn_norm = map_norm(eng->shards, dev, ld.pre_ffn_norm, desc.hidden_size);
      gl.post_ffn_norm = map_norm(eng->shards, dev, ld.post_ffn_norm, desc.hidden_size);
      gl.q_proj = map_linear(eng->shards, dev, ld.q_proj);
      gl.k_proj = map_linear(eng->shards, dev, ld.k_proj);
      gl.v_proj = map_linear(eng->shards, dev, ld.v_proj);
      gl.o_proj = map_linear(eng->shards, dev, ld.o_proj);
      gl.attn_gate_proj = map_linear(eng->shards, dev, ld.attn_gate_proj);
      gl.q_norm = map_norm(eng->shards, dev, ld.q_norm, desc.head_dim);
      gl.k_norm = map_norm(eng->shards, dev, ld.k_norm, desc.head_dim);
      gl.gate_proj = map_linear(eng->shards, dev, ld.gate_proj);
      gl.up_proj = map_linear(eng->shards, dev, ld.up_proj);
      gl.down_proj = map_linear(eng->shards, dev, ld.down_proj);
      gl.rope_theta = ld.rope_theta;
      gl.sliding_window = ld.sliding_window;
      gl.is_sliding = ld.is_sliding;
      gl.has_rope = ld.has_rope;
      eng->layers.push_back(gl);
    }

    if (desc.dflash.enabled) {
      auto& df = eng->dflash;
      const auto& d = desc.dflash;
      df.enabled = true;
      df.num_layers = d.num_layers;
      df.n_q = d.n_q;
      df.n_kv = d.n_kv;
      df.head_dim = d.head_dim;
      df.hidden_size = d.hidden_size;
      df.inter_size = d.inter_size;
      df.block_size = d.block_size;
      df.mask_token_id = d.mask_token_id;
      df.max_ctx = d.max_ctx;
      df.conv_taps = d.conv_taps;
      df.conv_group_size = d.conv_group_size;
      df.rope_theta = d.rope_theta;
      df.rms_eps = d.rms_eps;
      df.target_layer_ids.assign(d.target_layer_ids.begin(), d.target_layer_ids.end());
      df.fc = map_linear(eng->shards, dev, d.fc);
      df.hidden_norm = map_norm(eng->shards, dev, d.hidden_norm, d.hidden_size);
      df.final_norm = map_norm(eng->shards, dev, d.final_norm, d.hidden_size);
      if (d.selector_hidden_proj.present && d.selector_pred_cb.present &&
          d.selector_succ_cb.present && d.selector_rank > 0u && d.selector_top_k == 16u) {
        df.has_selector = true;
        df.selector_rank = d.selector_rank;
        df.selector_top_k = d.selector_top_k;
        df.selector_hidden_proj = map_linear(eng->shards, dev, d.selector_hidden_proj);
        const std::uint64_t cb_bytes =
            std::uint64_t(eng->vocab_size) * std::uint64_t(d.selector_rank) * 2ULL;
        df.selector_pred_cb =
            slice_shard(eng->shards, dev, d.selector_pred_cb.shard, d.selector_pred_cb.off, cb_bytes);
        df.selector_succ_cb =
            slice_shard(eng->shards, dev, d.selector_succ_cb.shard, d.selector_succ_cb.off, cb_bytes);
        df.selector_cb_is_f16 = d.selector_pred_cb.is_f16;
      }
      df.layers.reserve(d.layers.size());
      const std::size_t ring_bytes =
          std::size_t(d.n_kv) * std::size_t(d.max_ctx) * std::size_t(d.head_dim) * 2u;
      for (const auto& l : d.layers) {
        UnivDfGpuLayer gl;
        gl.input_norm = map_norm(eng->shards, dev, l.input_norm, d.hidden_size);
        gl.post_attn_norm = map_norm(eng->shards, dev, l.post_attn_norm, d.hidden_size);
        gl.q_proj = map_linear(eng->shards, dev, l.q_proj);
        gl.k_proj = map_linear(eng->shards, dev, l.k_proj);
        gl.v_proj = map_linear(eng->shards, dev, l.v_proj);
        gl.o_proj = map_linear(eng->shards, dev, l.o_proj);
        gl.q_norm = map_norm(eng->shards, dev, l.q_norm, d.head_dim);
        gl.k_norm = map_norm(eng->shards, dev, l.k_norm, d.head_dim);
        gl.gate_proj = map_linear(eng->shards, dev, l.gate_proj);
        gl.up_proj = map_linear(eng->shards, dev, l.up_proj);
        gl.down_proj = map_linear(eng->shards, dev, l.down_proj);
        if (l.attn_conv_base.present && l.attn_conv_proj.present) {
          gl.has_attn_conv = true;
          unpack_conv_base_to_f32(
              eng->shards, dev, l.attn_conv_base, d.conv_taps, d.hidden_size,
              gl.attn_conv_base_s0, gl.attn_conv_base_s1);
          gl.attn_conv_proj = map_linear(eng->shards, dev, l.attn_conv_proj);
        }
        if (l.mlp_conv_base.present && l.mlp_conv_proj.present) {
          gl.has_mlp_conv = true;
          unpack_conv_base_to_f32(
              eng->shards, dev, l.mlp_conv_base, d.conv_taps, d.hidden_size,
              gl.mlp_conv_base_s0, gl.mlp_conv_base_s1);
          gl.mlp_conv_proj = map_linear(eng->shards, dev, l.mlp_conv_proj);
        }
        gl.ring_k = [dev newBufferWithLength:ring_bytes options:MTLResourceStorageModePrivate];
        gl.ring_v = [dev newBufferWithLength:ring_bytes options:MTLResourceStorageModePrivate];
        df.layers.push_back(gl);
      }
    }

    ctx.commit_weight_residency();
    eng->kv_caches.resize(eng->num_layers);
    eng->prefer_metal4 = ctx.caps().has_metal4_queue;
    eng->stream = std::make_unique<OxilCommandStream>(eng->prefer_metal4, true);

    // 192 MiB private scratch arena covers M<=256 prefill chunks for H=6656, I=19968 cleanly!
    const std::uint64_t arena_bytes = 192ULL << 20;
    eng->arena = std::make_unique<OxilArena>(dev, arena_bytes, 64ULL << 10);
    eng->logits_bf16_buf = [dev newBufferWithLength:std::size_t(16u) * eng->vocab_size * 2u
                                            options:MTLResourceStorageModePrivate];
    eng->logits_f32_buf = [dev newBufferWithLength:std::size_t(16u) * eng->vocab_size * 4u
                                           options:MTLResourceStorageModeShared];
    eng->ensure_kv_capacity(4096u);
    eng->ensure_tok_buf(512u);
    if (eng->dflash.enabled) eng->ensure_tap_buf(512u);
    compile_univ_psos(*eng);
    warmup_univ_engine(*eng);

    std::lock_guard<std::mutex> lk(g_univ_mu);
    const std::uint64_t id = g_univ_next++;
    g_univ_engines.emplace(id, std::move(eng));
    return id;
  }
}

void oxil_metal_univ_destroy(std::uint64_t handle) {
  std::lock_guard<std::mutex> lk(g_univ_mu);
  g_univ_engines.erase(handle);
}

void oxil_metal_univ_reset(std::uint64_t handle) {
  auto& eng = require_univ_engine(handle);
  eng.kv_pos = 0u;
  eng.dflash.ctx_len = 0u;
  eng.dflash.write_head = 0u;
  eng.dflash.ctx_pos = 0;
  eng.dflash.last_tap_tokens = 0u;
}

void oxil_metal_univ_truncate(std::uint64_t handle, std::uint32_t keep_pos) {
  auto& eng = require_univ_engine(handle);
  if (keep_pos >= eng.kv_pos) return;
  const std::uint32_t dropped = eng.kv_pos - keep_pos;
  bool has_sliding = false;
  for (const auto& ly : eng.layers) {
    if (ly.is_sliding) { has_sliding = true; break; }
  }
  if (has_sliding && dropped > eng.sliding_slack) {
    // Sliding ring slots beyond slack may have been overwritten; caller will re-prefill cleanly.
    oxil_metal_univ_reset(handle);
    return;
  }
  eng.kv_pos = keep_pos;
  if (eng.dflash.enabled) {
    if (dropped <= eng.dflash.ctx_len) {
      eng.dflash.ctx_len -= dropped;
      eng.dflash.write_head = (eng.dflash.write_head + eng.dflash.max_ctx - (dropped % eng.dflash.max_ctx))
                              % eng.dflash.max_ctx;
      eng.dflash.ctx_pos -= static_cast<std::int32_t>(dropped);
    } else {
      eng.dflash.ctx_len = 0u;
      eng.dflash.write_head = 0u;
      eng.dflash.ctx_pos = 0;
    }
  }
}

std::uint32_t oxil_metal_univ_kv_pos(std::uint64_t handle) {
  return require_univ_engine(handle).kv_pos;
}

std::uint64_t oxil_metal_univ_kv_bytes(std::uint64_t handle) {
  const auto& eng = require_univ_engine(handle);
  std::uint64_t tot = 0u;
  for (const auto& kv : eng.kv_caches) {
    if (kv.k_buf) tot += kv.k_buf.length;
    if (kv.v_buf) tot += kv.v_buf.length;
  }
  return tot;
}

bool oxil_metal_univ_selftest() {
  @autoreleasepool {
    auto& ctx = OxilContext::instance();
    id<MTLDevice> dev = ctx.device();
    if (!dev) return false;
    const bool bf16_hw = ctx.caps().has_metal32_bfloat;
    const std::uint32_t lv = bf16_hw ? 32u : 31u;
    const std::string ops_src = build_univ_ops_source(bf16_hw);
    const std::string attn_src = build_univ_attn_source(bf16_hw);
    const std::string df_src = build_univ_dflash_source(bf16_hw);
    id<MTLComputePipelineState> pso_rms =
        ctx.get_pipeline("univ_selftest_rms", ops_src.c_str(), "univ_rmsnorm_or_res", lv);
    id<MTLComputePipelineState> pso_prp =
        ctx.get_pipeline("univ_selftest_prp", ops_src.c_str(), "univ_post_res_and_prenorm", lv);
    id<MTLComputePipelineState> pso_softcap =
        ctx.get_pipeline("univ_selftest_sc", ops_src.c_str(), "univ_logits_to_f32", lv);
    if (!pso_rms || !pso_prp || !pso_softcap) return false;
    if (!ctx.get_pipeline("univ_selftest_emb", ops_src.c_str(), "univ_embed_tokens", lv) ||
        !ctx.get_pipeline("univ_selftest_qk", ops_src.c_str(), "univ_qk_prep_and_kv_write", lv) ||
        !ctx.get_pipeline("univ_selftest_gate", ops_src.c_str(), "univ_gated_elem", lv) ||
        !ctx.get_pipeline("univ_selftest_attns", attn_src.c_str(), "univ_flash_attn_split", lv) ||
        !ctx.get_pipeline("univ_selftest_attngqa", attn_src.c_str(), "univ_flash_attn_gqa_m1", lv) ||
        !ctx.get_pipeline("univ_selftest_attnmma", attn_src.c_str(), "univ_flash_attn_mma", lv) ||
        !ctx.get_pipeline("univ_selftest_attnpf", attn_src.c_str(), "univ_flash_attn_prefill_bq64", lv) ||
        !ctx.get_pipeline("univ_selftest_attnr", attn_src.c_str(), "univ_flash_attn_reduce", lv) ||
        !ctx.get_pipeline("univ_selftest_dfemb", df_src.c_str(), "oxil_dflash_embed_block", lv) ||
        !ctx.get_pipeline("univ_selftest_dfattn", df_src.c_str(), "univ_df_ring_attn", lv) ||
        !ctx.get_pipeline("univ_selftest_dft1", df_src.c_str(), "univ_df_topk16_s1", lv) ||
        !ctx.get_pipeline("univ_selftest_dft2", df_src.c_str(), "univ_df_topk16_s2", lv) ||
        !ctx.get_pipeline("univ_selftest_dfpair", df_src.c_str(), "univ_df_pair_scores", lv)) {
      return false;
    }

    // Verify centered RMSNorm (1+w) + softcap tanh numerically on GPU.
    constexpr std::uint32_t H = 256u;
    std::vector<std::uint16_t> x_bf(H), w_bf(H);
    for (std::uint32_t i = 0u; i < H; ++i) {
      float xv = (i % 2u == 0u) ? 2.0f : -2.0f;
      float wv = 0.5f; // (1 + 0.5) = 1.5 -> rms=2 -> x/2 * 1.5 = +/-1.5
      std::uint32_t xb, wb;
      std::memcpy(&xb, &xv, 4);
      std::memcpy(&wb, &wv, 4);
      x_bf[i] = std::uint16_t(xb >> 16u);
      w_bf[i] = std::uint16_t(wb >> 16u);
    }
    id<MTLBuffer> bx = [dev newBufferWithBytes:x_bf.data() length:H * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bw = [dev newBufferWithBytes:w_bf.data() length:H * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> by = [dev newBufferWithLength:H * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bf32 = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];

    OxilCommandStream stream(false, false);
    stream.begin();
    struct { std::uint32_t M, H; float eps; std::uint32_t zc, wl, f16, hr, sn, ep, p0, p1, p2; } rp{
        1u, H, 1e-5f, 1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    stream.set_pipeline(pso_rms);
    stream.set_buffer(OxilArena::wrap(bx, 0, H * 2u), 0);
    stream.set_buffer(OxilArena::wrap(bw, 0, H * 2u), 1);
    stream.set_buffer(OxilArena::wrap(bx, 0, H * 2u), 2);
    stream.set_buffer(OxilArena::wrap(by, 0, H * 2u), 3);
    stream.set_buffer(OxilArena::wrap(by, 0, H * 2u), 4);
    stream.set_buffer(OxilArena::wrap(bf32, 0, H * 4u), 5);
    stream.set_bytes(&rp, sizeof(rp), 6);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    stream.barrier();

    struct { std::uint32_t count; float mult, softcap; std::uint32_t pad0; } lp{H, 2.0f, 20.0f, 0u};
    stream.set_pipeline(pso_softcap);
    stream.set_buffer(OxilArena::wrap(by, 0, H * 2u), 0);
    stream.set_buffer(OxilArena::wrap(bf32, 0, H * 4u), 1);
    stream.set_bytes(&lp, sizeof(lp), 2);
    stream.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    stream.commit_and_wait();

    const float* out = static_cast<const float*>(bf32.contents);
    const float expected = 20.0f * std::tanh(3.0f / 20.0f);
    for (std::uint32_t i = 0u; i < H; ++i) {
      const float exp_i = (i % 2u == 0u) ? expected : -expected;
      if (std::fabs(out[i] - exp_i) > 0.02f) return false;
    }

    // Verify GQA+M `univ_flash_attn_mma` matches `univ_flash_attn_split` on BF16 + TQ4 (causal + Split-K)!
    id<MTLComputePipelineState> pso_as =
        ctx.get_pipeline("univ_selftest_attns", attn_src.c_str(), "univ_flash_attn_split", lv);
    id<MTLComputePipelineState> pso_ag =
        ctx.get_pipeline("univ_selftest_attngqa", attn_src.c_str(), "univ_flash_attn_gqa_m1", lv);
    id<MTLComputePipelineState> pso_am =
        ctx.get_pipeline("univ_selftest_attnmma", attn_src.c_str(), "univ_flash_attn_mma", lv);
    id<MTLComputePipelineState> pso_apf =
        ctx.get_pipeline("univ_selftest_attnpf", attn_src.c_str(), "univ_flash_attn_prefill_bq64", lv);
    id<MTLComputePipelineState> pso_ar =
        ctx.get_pipeline("univ_selftest_attnr", attn_src.c_str(), "univ_flash_attn_reduce", lv);
    constexpr std::uint32_t aM = 8u, aNQ = 16u, aNKV = 2u, aD = 128u, aCap = 144u, aPos = 128u, aSp = 2u;
    std::vector<std::uint16_t> q_h(aM * aNQ * aD);
    std::vector<std::uint16_t> k_h(aNKV * aCap * aD), v_h(aNKV * aCap * aD);
    std::uint64_t rng = 0x123456789ABCDEFULL;
    auto rf_f = [&]() {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / float(1u << 24)) * 2.0f - 1.0f;
    };
    auto to_bf = [](float f) {
      std::uint32_t u = 0; std::memcpy(&u, &f, 4); return std::uint16_t((u + 0x7FFFu) >> 16u);
    };
    for (auto& e : q_h) e = to_bf(rf_f());
    // Add monotone ramp across positions so online softmax `need_rescale` triggers on every tile!
    for (std::uint32_t h = 0u; h < aNKV; ++h) {
      for (std::uint32_t p = 0u; p < aCap; ++p) {
        const float boost = 0.05f * float(p);
        for (std::uint32_t d = 0u; d < aD; ++d) {
          k_h[(h * aCap + p) * aD + d] = to_bf(rf_f() + (d == 0u ? boost : 0.0f));
          v_h[(h * aCap + p) * aD + d] = to_bf(rf_f());
        }
      }
    }
    // Also pack valid TQ4 KV buffers (72 bytes/head = 64B nibbles + 4 half scales) to test kv_mode=1!
    const std::size_t tq_hb = (aD >> 1u) + (aD >> 5u) * 2u;
    std::vector<std::uint8_t> k_tq(aNKV * aCap * tq_hb, 0u), v_tq(aNKV * aCap * tq_hb, 0u);
    for (std::size_t i = 0u; i < aNKV * aCap; ++i) {
      for (std::uint32_t j = 0u; j < (aD >> 1u); ++j) {
        k_tq[i * tq_hb + j] = std::uint8_t(((i * 7u + j * 13u) & 0xFu) | (((i * 3u + j * 5u + 1u) & 0xFu) << 4u));
        v_tq[i * tq_hb + j] = std::uint8_t(((i * 11u + j * 3u) & 0xFu) | (((i * 5u + j * 9u + 2u) & 0xFu) << 4u));
      }
      for (std::uint32_t b = 0u; b < (aD >> 5u); ++b) {
        const std::uint16_t sc_h = 0x3000u; // half(0.125)
        std::memcpy(k_tq.data() + i * tq_hb + (aD >> 1u) + b * 2u, &sc_h, 2u);
        std::memcpy(v_tq.data() + i * tq_hb + (aD >> 1u) + b * 2u, &sc_h, 2u);
      }
    }
    id<MTLBuffer> bq = [dev newBufferWithBytes:q_h.data() length:q_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk = [dev newBufferWithBytes:k_h.data() length:k_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv = [dev newBufferWithBytes:v_h.data() length:v_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bk_tq = [dev newBufferWithBytes:k_tq.data() length:k_tq.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bv_tq = [dev newBufferWithBytes:v_tq.data() length:v_tq.size() options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_ref = [dev newBufferWithLength:q_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_mma = [dev newBufferWithLength:q_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_gqa = [dev newBufferWithLength:q_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bo_pf = [dev newBufferWithLength:q_h.size() * 2u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpo = [dev newBufferWithLength:aM * aNQ * aSp * aD * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpm = [dev newBufferWithLength:aM * aNQ * aSp * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bpl = [dev newBufferWithLength:aM * aNQ * aSp * 4u options:MTLResourceStorageModeShared];
    for (std::uint32_t mode = 0u; mode <= 1u; ++mode) {
      for (std::uint32_t sp : {1u, aSp}) {
        struct {
          std::uint32_t M, n_q, n_kv, head_dim, pos_base, kv_cap, sliding_window, is_sliding, kv_mode, num_splits;
          float attn_scale; std::uint32_t pad0;
        } ap{aM, aNQ, aNKV, aD, aPos, aCap, 0u, 0u, mode, sp, 1.0f / std::sqrt(float(aD)), 0u};
        id<MTLBuffer> use_k = (mode == 0u) ? bk : bk_tq;
        id<MTLBuffer> use_v = (mode == 0u) ? bv : bv_tq;
        auto run_attn = [&](id<MTLComputePipelineState> pso, MTLSize grid, id<MTLBuffer> dst, std::uint32_t tgsz = 128u) {
          OxilCommandStream st(false, false);
          st.begin();
          st.set_pipeline(pso);
          st.set_buffer(OxilArena::wrap(bq, 0, bq.length), 0);
          st.set_buffer(OxilArena::wrap(use_k, 0, use_k.length), 1);
          st.set_buffer(OxilArena::wrap(use_v, 0, use_v.length), 2);
          st.set_buffer(OxilArena::wrap(dst, 0, dst.length), 3);
          st.set_buffer(OxilArena::wrap(bpo, 0, bpo.length), 4);
          st.set_buffer(OxilArena::wrap(bpm, 0, bpm.length), 5);
          st.set_buffer(OxilArena::wrap(bpl, 0, bpl.length), 6);
          st.set_bytes(&ap, sizeof(ap), 7);
          st.dispatch(grid, MTLSizeMake(tgsz, 1, 1));
          if (sp > 1u) {
            st.barrier();
            st.set_pipeline(pso_ar);
            st.set_buffer(OxilArena::wrap(bpo, 0, bpo.length), 0);
            st.set_buffer(OxilArena::wrap(bpm, 0, bpm.length), 1);
            st.set_buffer(OxilArena::wrap(bpl, 0, bpl.length), 2);
            st.set_buffer(OxilArena::wrap(dst, 0, dst.length), 3);
            st.set_bytes(&ap, sizeof(ap), 4);
            st.dispatch(MTLSizeMake(1, aNQ, aM), MTLSizeMake(32, 1, 1));
          }
          st.commit_and_wait();
        };
        const std::uint32_t aGqa = aNQ / aNKV;
        run_attn(pso_as, MTLSizeMake(sp, aNQ, aM), bo_ref);
        run_attn(pso_am, MTLSizeMake(sp, (aM * aGqa + 15u) / 16u, aNKV), bo_mma);
        run_attn(pso_ag, MTLSizeMake(sp, ((aGqa + 1u) / 2u) * aNKV, aM), bo_gqa);
        run_attn(pso_apf, MTLSizeMake(sp, (aM * aGqa + 63u) / 64u, aNKV), bo_pf, 512u);
        const auto* r_ptr = static_cast<const std::uint16_t*>(bo_ref.contents);
        const auto* m_ptr = static_cast<const std::uint16_t*>(bo_mma.contents);
        const auto* g_ptr = static_cast<const std::uint16_t*>(bo_gqa.contents);
        const auto* p_ptr = static_cast<const std::uint16_t*>(bo_pf.contents);
        float max_em = 0.0f, max_eg = 0.0f, max_ep = 0.0f;
        for (std::size_t i = 0u; i < q_h.size(); ++i) {
          std::uint32_t ru = std::uint32_t(r_ptr[i]) << 16u, mu = std::uint32_t(m_ptr[i]) << 16u;
          std::uint32_t gu = std::uint32_t(g_ptr[i]) << 16u, pu = std::uint32_t(p_ptr[i]) << 16u;
          float rv = 0.0f, mv = 0.0f, gv = 0.0f, pv = 0.0f;
          std::memcpy(&rv, &ru, 4); std::memcpy(&mv, &mu, 4);
          std::memcpy(&gv, &gu, 4); std::memcpy(&pv, &pu, 4);
          max_em = std::max(max_em, std::fabs(rv - mv));
          max_eg = std::max(max_eg, std::fabs(rv - gv));
          max_ep = std::max(max_ep, std::fabs(rv - pv));
        }
        if (max_em > 0.015f || max_eg > 0.015f || max_ep > 0.015f) return false;
      }
    }
    return true;
  }
}

}  // namespace oxil::metal
