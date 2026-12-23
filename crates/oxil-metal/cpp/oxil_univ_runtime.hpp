#pragma once

#include "oxil_arena.hpp"
#include "oxil_context.hpp"
#include "oxil_encoder.hpp"
#include "oxil_qgemm.hpp"
#include "oxil_types.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

#ifdef __OBJC__

constexpr std::uint32_t kUnivMaxBatchSlots = 32u;
inline bool glimmer_enabled(const char* key) {
  const auto on = [](const char* name) {
    const char* value = std::getenv(name);
    return !value || std::strcmp(value, "1") == 0;
  };
  return on("OXIL_UNIV_GLIMMER_OPTS") && on(key);
}
constexpr std::uint32_t kCandidateStride = 1024u;
id<MTLComputePipelineState> get_univ_candidates();

struct UnivShardMap {
  void* mmap_ptr = nullptr;
  std::size_t mmap_len = 0;
  std::vector<id<MTLBuffer>> windows;
  std::vector<id<MTLBuffer>> straddle_bufs;
};

struct UnivGpuLinear {
  BufRef w;
  BufRef s;
  BufRef b;
  std::uint32_t rows = 0;
  std::uint32_t cols = 0;
  std::uint32_t bits = 0;
  std::uint32_t gs = 64;
  bool is_f16 = false;
  bool present = false;
};

struct UnivGpuNorm {
  BufRef buf;
  bool is_f16 = false;
  bool present = false;
};

struct UnivGpuLayer {
  UnivGpuNorm input_norm;
  UnivGpuNorm post_attn_norm;
  UnivGpuNorm pre_ffn_norm;
  UnivGpuNorm post_ffn_norm;
  UnivGpuLinear q_proj;
  UnivGpuLinear k_proj;
  UnivGpuLinear v_proj;
  UnivGpuLinear o_proj;
  UnivGpuLinear attn_gate_proj;
  UnivGpuNorm q_norm;
  UnivGpuNorm k_norm;
  UnivGpuLinear gate_proj;
  UnivGpuLinear up_proj;
  UnivGpuLinear down_proj;
  float rope_theta = 500000.0f;
  std::uint32_t sliding_window = 0;
  bool is_sliding = false;
  bool has_rope = true;
};

struct UnivKvLayer {
  id<MTLBuffer> k_buf = nil;
  id<MTLBuffer> v_buf = nil;
  std::uint32_t cap = 0;
  bool is_sliding = false;
};

/// Isolated per-session KV cache + optional lazy DFlash-2 ring buffers for multi-slot
/// `HotSessionPool` and `B = 1..32` continuous batching.
struct UnivSessionSlot {
  std::uint32_t slot_id = 0;
  std::vector<UnivKvLayer> kv_caches;
  std::uint32_t kv_pos = 0;
  // Optional per-slot DFlash-2 ring buffers (allocated lazily on solo slots; 0 B on batch slots).
  bool has_df_ring = false;
  std::vector<id<MTLBuffer>> df_ring_k;
  std::vector<id<MTLBuffer>> df_ring_v;
  std::uint32_t df_ctx_len = 0;
  std::uint32_t df_write_head = 0;
  std::int32_t df_ctx_pos = 0;
};

struct UnivDfGpuLayer {
  UnivGpuNorm input_norm;
  UnivGpuNorm post_attn_norm;
  UnivGpuLinear q_proj;
  UnivGpuLinear k_proj;
  UnivGpuLinear v_proj;
  UnivGpuLinear o_proj;
  UnivGpuNorm q_norm;
  UnivGpuNorm k_norm;
  UnivGpuLinear gate_proj;
  UnivGpuLinear up_proj;
  UnivGpuLinear down_proj;
  // Optional dynamic grouped convolutions (Muse Glimmer DFlash-2):
  bool has_attn_conv = false;
  id<MTLBuffer> attn_conv_base_s0 = nil;
  id<MTLBuffer> attn_conv_base_s1 = nil;
  UnivGpuLinear attn_conv_proj;
  bool has_mlp_conv = false;
  id<MTLBuffer> mlp_conv_base_s0 = nil;
  id<MTLBuffer> mlp_conv_base_s1 = nil;
  UnivGpuLinear mlp_conv_proj;
};

struct UnivTree {
  std::uint32_t tokens[16]{};
  std::uint32_t parents[16]{};
  std::uint32_t ancestors[16]{};
  std::uint64_t paths[16]{}; // physical row at each logical depth, four bits each
  std::uint32_t depths[2]{};
  std::uint32_t size = 0;
  std::uint32_t selected = 0;
  std::uint32_t slot = 0;
  std::uint32_t position = 0;
};

struct UnivJoinedKv {
  unsigned count = 0, write_head = 0;
  std::int32_t start = 0;
  BufRef hidden, k, v, prescaled, scale;
};

struct UnivDFlashState {
  bool enabled = false;
  std::uint32_t num_layers = 0;
  std::uint32_t n_q = 0;
  std::uint32_t n_kv = 0;
  std::uint32_t head_dim = 128;
  std::uint32_t hidden_size = 0;
  std::uint32_t inter_size = 0;
  std::uint32_t block_size = 16;
  std::uint32_t mask_token_id = 0;
  std::uint32_t max_ctx = 2048;
  std::uint32_t conv_taps = 2;
  std::uint32_t conv_group_size = 16;
  float rope_theta = 500000.0f;
  float rms_eps = 1e-5f;
  std::vector<std::uint32_t> target_layer_ids;
  UnivGpuLinear fc;
  UnivGpuNorm hidden_norm;
  UnivGpuNorm final_norm;
  bool has_selector = false;
  std::uint32_t selector_rank = 0;
  std::uint32_t selector_top_k = 16;
  UnivGpuLinear selector_hidden_proj;
  BufRef selector_pred_cb;
  BufRef selector_succ_cb;
  bool selector_cb_is_f16 = false;
  std::vector<UnivDfGpuLayer> layers;
  // Last target hidden taps buffer `[max_tap_tokens, num_taps * H]` BF16 (bound to active slot).
  id<MTLBuffer> tap_buf = nil;
  std::uint32_t tap_cap = 0;
  std::uint32_t last_tap_tokens = 0;
  UnivTree tree;
  std::int32_t last_tap_start_pos = 0;
};

struct UnivPsos {
  id<MTLComputePipelineState> embed = nil;
  id<MTLComputePipelineState> rmsnorm = nil;
  id<MTLComputePipelineState> post_res_prenorm = nil;
  id<MTLComputePipelineState> qk_prep = nil;
  id<MTLComputePipelineState> gated_elem = nil;
  id<MTLComputePipelineState> tap_copy = nil;
  id<MTLComputePipelineState> logits_f32 = nil;
  id<MTLComputePipelineState> attn_split = nil;
  id<MTLComputePipelineState> attn_gqa_m1 = nil;
  id<MTLComputePipelineState> attn_mma = nil;
  id<MTLComputePipelineState> attn_prefill = nil;
  id<MTLComputePipelineState> attn_prefill_bq32 = nil;
  id<MTLComputePipelineState> attn_reduce = nil;
  // DFlash-2 pipelines (compiled lazily when dflash.enabled):
  id<MTLComputePipelineState> df_embed = nil;
  id<MTLComputePipelineState> df_rmsnorm = nil;
  id<MTLComputePipelineState> df_add = nil;
  id<MTLComputePipelineState> df_conv = nil;
  id<MTLComputePipelineState> df_ctx_scatter = nil;
  id<MTLComputePipelineState> df_qk_prep = nil;
  id<MTLComputePipelineState> df_ring_attn = nil;
  id<MTLComputePipelineState> df_ring_attn_mma = nil;
  id<MTLComputePipelineState> df_topk16_s1 = nil;
  id<MTLComputePipelineState> df_topk16_s2 = nil;
  id<MTLComputePipelineState> df_pair_scores = nil;
};

struct UnivEngineImpl {
  ~UnivEngineImpl();

  std::mutex mu;
  bool reference_forward = false;
  std::uint32_t hidden_size = 0;
  std::uint32_t intermediate_size = 0;
  std::uint32_t vocab_size = 0;
  std::uint32_t num_layers = 0;
  std::uint32_t num_heads = 0;
  std::uint32_t num_kv_heads = 0;
  std::uint32_t head_dim = 128;
  float rms_norm_eps = 1e-5f;
  float post_norm_eps = 1e-8f;
  float attn_scale = 0.08838835f;
  float qk_scale_factor = 1.0f;
  float embed_scale = 1.0f;
  float output_multiplier = 1.0f;
  float final_logit_softcap = 0.0f;
  bool norm_embed_weightless = false;
  bool layer_norms_zero_centered = false;
  bool final_norm_zero_centered = false;
  std::uint32_t qk_norm_mode = 0; // 0=none, 1=weightless, 2=w, 3=1+w
  bool use_gelu_tanh = false;
  std::uint32_t kv_mode = 1; // 0=BF16, 1=TQ4
  bool has_sliding_layers = false;
  std::uint32_t sliding_slack = 1024;

  std::vector<UnivShardMap> shards;
  std::vector<id<MTLBuffer>> owned_bufs;
  UnivGpuLinear embed_tokens;
  UnivGpuNorm final_norm;
  UnivGpuLinear lm_head;
  std::vector<UnivGpuLayer> layers;

  // Multi-slot session state (slot 0 always exists as the default slot).
  std::unordered_map<std::uint32_t, std::unique_ptr<UnivSessionSlot>> slots;
  std::uint32_t active_slot_id = 0;
  std::uint32_t next_slot_id = 1;

  UnivDFlashState dflash;
  UnivPsos psos;
  std::unique_ptr<OxilCommandStream> stream;
  std::unique_ptr<OxilArena> arena;
  OxilBatchResidency res_cache;
  bool prefer_metal4 = false;

  // Dynamic Split-K scratch buffers (grown on demand; 256B-aligned per row for batching):
  id<MTLBuffer> attn_partial_out = nil;
  id<MTLBuffer> attn_partial_m = nil;
  id<MTLBuffer> attn_partial_l = nil;
  std::uint32_t attn_partial_cap_splits = 0;
  std::uint32_t attn_partial_cap_m = 0;

  // Ephemeral output buffers:
  id<MTLBuffer> tok_ids_buf = nil;
  id<MTLBuffer> logits_bf16_buf = nil;
  id<MTLBuffer> logits_f32_buf = nil;
  std::uint32_t tok_ids_cap = 0;
  std::uint32_t logits_cap_rows = 0;

  UnivSessionSlot& active_slot();
  UnivSessionSlot& require_slot(std::uint32_t slot_id);
  std::unique_ptr<UnivSessionSlot> alloc_slot(
      std::uint32_t slot_id, std::uint32_t initial_kv_cap, bool with_dflash);
  void ensure_slot_kv_capacity(UnivSessionSlot& sl, std::uint32_t needed_pos);
  void ensure_slot_dflash_ring(UnivSessionSlot& sl);
  void reset_slot_locked(UnivSessionSlot& sl, bool shrink_kv);
  void truncate_slot_locked(UnivSessionSlot& sl, std::uint32_t keep_pos);
  std::uint64_t slot_mem_bytes_locked(const UnivSessionSlot& sl) const;
  std::uint64_t total_kv_bytes_locked() const;

  void ensure_attn_partials(std::uint32_t m, std::uint32_t splits, bool flat_target = false);
  void ensure_tok_buf(std::uint32_t m);
  void ensure_tap_buf(std::uint32_t m);
  void ensure_logits_buf(std::uint32_t rows);
  void attach_residency(bool include_dflash);
  void attach_residency_slots(
      UnivSessionSlot* const* bslots, std::uint32_t count, bool include_dflash);

  void run_target_forward(
      const std::uint32_t* tokens,
      std::uint32_t m,
      bool capture_taps,
      bool only_last_head,
      bool return_logits,
      float* out_logits,
      std::uint32_t* out_argmax, bool tree = false, float sparse_temp = 0.0f);
  void run_batch_forward(
      UnivSessionSlot* const* bslots,
      const std::uint32_t* tokens,
      std::uint32_t B,
      bool return_logits,
      float* out_logits,
      std::uint32_t* out_argmax);
  void scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos);
  void encode_scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos,
                                  UnivJoinedKv* joined = nullptr, unsigned width = 0);
  void run_dflash_draft(std::uint32_t anchor_id, std::uint32_t block_size, std::uint32_t* out_ids);
  void run_dflash_commit_and_draft(
      std::uint32_t n_accepted,
      std::uint32_t anchor_id,
      std::uint32_t block_size,
      std::uint32_t* out_ids);
};

UnivEngineImpl& require_univ_engine(std::uint64_t handle);
void encode_univ_tree(UnivEngineImpl& eng, unsigned anchor, unsigned width);
void read_univ_tree(UnivEngineImpl& eng, unsigned anchor, unsigned width);
void compact_univ_tree(UnivEngineImpl& eng, unsigned count);
void compile_univ_psos(UnivEngineImpl& eng);
void warmup_univ_engine(UnivEngineImpl& eng);
std::uint32_t univ_choose_attn_splits(
    std::uint32_t m, std::uint32_t n_q, std::uint32_t n_kv, std::uint32_t span, std::uint32_t mode);
void encode_univ_linear(
    OxilCommandStream& stream,
    OxilArena& arena,
    const BufRef& x,
    const UnivGpuLinear& lin,
    const BufRef& y,
    std::uint32_t m,
    const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr);

#endif

}  // namespace oxil::metal
