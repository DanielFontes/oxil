#pragma once

#include "oxil_arena.hpp"
#include "oxil_context.hpp"
#include "oxil_encoder.hpp"
#include "oxil_gpu_sampling.hpp"
#include "oxil_qgemm.hpp"
#include "oxil_types.hpp"
#include "shaders/attn_splits_plan.hpp"
#include "shaders/univ_kv_q4.hpp"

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

struct UnivDraftLatticeOut;
struct UnivTreeKickOut;
struct UnivSampleRowDesc;
struct UnivSampleOut;
struct UnivBatchSpecLaneDesc;
struct UnivBatchDFlashLaneDesc;
struct UnivBatchDFlashOut;

// Track F2: Zero-readback GPU-sampled batch decode + ragged multi-lane speculative decode (`B=1..32`).
UnivSampleOut oxil_metal_univ_decode_batch_sampled(
    std::uint64_t handle, rust::Slice<const std::uint32_t> slot_ids, rust::Slice<const std::uint32_t> tokens,
    rust::Slice<const UnivSampleRowDesc> rows, rust::Slice<const std::uint32_t> penalty_words,
    std::uint32_t penalty_stride, rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row);

UnivSampleOut oxil_metal_univ_forward_batch_spec(
    std::uint64_t handle, rust::Slice<const UnivBatchSpecLaneDesc> lanes, rust::Slice<const std::uint32_t> tokens,
    rust::Slice<const std::int8_t> parents, rust::Slice<const UnivSampleRowDesc> rows,
    rust::Slice<const std::uint32_t> penalty_words, std::uint32_t penalty_stride,
    rust::Slice<const std::uint32_t> constraint_mask, std::uint32_t mask_words_per_row, bool capture_taps);

UnivBatchDFlashOut oxil_metal_univ_dflash_batch_commit_draft(
    std::uint64_t handle, rust::Slice<const UnivBatchDFlashLaneDesc> lanes);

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

// Shared host ABI mirrors for Universal Metal shaders (16B aligned).
struct alignas(16) UnivQkPrepParamsHost {
  std::uint32_t M = 0u, n_q = 0u, n_kv = 0u, head_dim = 128u;
  std::uint32_t pos_base = 0u, kv_cap = 0u, is_sliding = 0u, has_rope = 1u;
  float neg_log2_step = 0.0f, rms_eps = 1e-5f, qk_scale_factor = 1.0f;
  std::uint32_t qk_norm_mode = 0u, qk_norm_is_f16 = 0u, kv_mode = 0u, interleaved_rope = 0u, pad1 = 0u;
  std::uint32_t q_kvh_major = 0u, tree_active = 0u, depth_packed[2] = {};
};
static_assert(sizeof(UnivQkPrepParamsHost) == 80u, "UnivQkPrepParamsHost must be 80B");

struct alignas(16) UnivAttnParamsHost {
  std::uint32_t M = 0u, n_q = 0u, n_kv = 0u, head_dim = 128u;
  std::uint32_t pos_base = 0u, kv_cap = 0u, sliding_window = 0u, is_sliding = 0u;
  std::uint32_t kv_mode = 0u, num_splits = 1u;
  float attn_scale = 0.08838835f;
  std::uint32_t pad0 = 0u;
  std::uint32_t has_attn_gate = 0u, pass_page_begin = 0u, pass_page_end = 0u, pass_flags = 0u;
  std::uint32_t tree_active = 0u, depth_packed[2] = {}, tree_mask_packed[8] = {}, pad_end = 0u;
};
static_assert(sizeof(UnivAttnParamsHost) == 112u, "UnivAttnParamsHost must be 112B");

struct alignas(16) UnivDfSelectParamsHost {
  std::uint32_t S = 0u, V = 0u, R = 0u, anchor_id = 0u;
  float out_mult = 1.0f, softcap = 0.0f;
  std::uint32_t cb_is_f16 = 0u, pad0 = 0u;
  std::uint32_t vocab_prefix = 0u, vocab_tail_start = 0u, pad1 = 0u, pad2 = 0u;
};
static_assert(sizeof(UnivDfSelectParamsHost) == 48u, "UnivDfSelectParamsHost must be 48B");

struct alignas(16) UnivAcceptResultHost {
  std::uint32_t keep = 0u, accepted = 0u, next_anchor_id = 0u, hit_eos = 0u;
  std::uint32_t commit_idx[16] = {};
};
static_assert(sizeof(UnivAcceptResultHost) == 80u, "UnivAcceptResultHost must be 80B");

struct alignas(16) UnivAcceptParamsHost {
  std::uint32_t tree_len = 0u, remaining_budget = 0u, n_eos = 0u, pad0 = 0u;
  std::uint32_t eos_ids[4] = {};
};
static_assert(sizeof(UnivAcceptParamsHost) == 32u, "UnivAcceptParamsHost must be 32B");

struct alignas(16) UnivDfAheadPrepParamsHost {
  std::uint32_t pos_base = 0u, df_ctx_len = 0u, df_write_head = 0u, max_ctx = 2048u;
};
static_assert(sizeof(UnivDfAheadPrepParamsHost) == 16u, "UnivDfAheadPrepParamsHost must be 16B");

struct alignas(16) UnivDfGatherTapsParamsHost {
  std::uint32_t width = 0u, keep = 0u, max_keep = 0u, pad0 = 0u;
  std::uint32_t commit_idx[16] = {};
};
static_assert(sizeof(UnivDfGatherTapsParamsHost) == 80u, "UnivDfGatherTapsParamsHost must be 80B");

struct alignas(16) UnivDfGatherTapsIndirectParamsHost {
  std::uint32_t width = 0u, max_keep = 0u, pad0 = 0u, pad1 = 0u;
};
static_assert(sizeof(UnivDfGatherTapsIndirectParamsHost) == 16u, "UnivDfGatherTapsIndirectParamsHost must be 16B");

struct UnivVocabTier {
  std::uint32_t prefix_rows = 0u;
  std::uint32_t tail_start = 0u;
  std::uint32_t out_n = 0u;
};

// 64-token sliding 3-tier narrow vocabulary window (`V in {202048, 248320, 151936}`).
struct UnivVocabWindow {
  std::uint64_t non_narrow_mask = 0ULL;
  std::uint64_t non_subset_mask = 0ULL;
  std::uint32_t t0 = 0u, t1 = 0u, tail_start = 0u, vocab = 0u;

  void init(std::uint32_t vocab_size) noexcept {
    vocab = vocab_size;
    if (vocab_size == 202048u) { t0 = 81920u; t1 = 131072u; tail_start = 200000u; }
    else if (vocab_size == 248320u) { t0 = 95744u; t1 = 148288u; tail_start = 248000u; }
    else if (vocab_size == 151936u) { t0 = 65536u; t1 = 114688u; tail_start = 151616u; }
    else { t0 = 0u; t1 = 0u; tail_start = 0u; }
    reset();
  }
  void reset() noexcept { non_narrow_mask = 0ULL; non_subset_mask = 0ULL; }
  void observe(std::uint32_t id) noexcept {
    if (t0 == 0u) return;
    const bool in_tail = (id >= tail_start && id < vocab);
    non_narrow_mask = (non_narrow_mask << 1u) | ((id < t0 || in_tail) ? 0ULL : 1ULL);
    non_subset_mask = (non_subset_mask << 1u) | ((id < t1 || in_tail) ? 0ULL : 1ULL);
  }
  UnivVocabTier select_tier(std::uint32_t vocab_size, std::uint32_t anchor_id) const noexcept {
    static const bool kDisabled = []() {
      const char* v = std::getenv("OXIL_UNIV_NO_NARROW_VOCAB");
      return v != nullptr && (v[0] == '1' || v[0] == 't' || v[0] == 'T');
    }();
    if (kDisabled || t0 == 0u || vocab_size != vocab) return {0u, 0u, vocab_size};
    const bool a_tail = (anchor_id >= tail_start && anchor_id < vocab_size);
    const std::uint32_t tail_n = vocab_size - tail_start;
    if (non_narrow_mask == 0ULL && (anchor_id < t0 || a_tail)) return {t0, tail_start, t0 + tail_n};
    if (non_subset_mask == 0ULL && (anchor_id < t1 || a_tail)) return {t1, tail_start, t1 + tail_n};
    return {0u, 0u, vocab_size};
  }
};

struct UnivShardMap {
  void* mmap_ptr = nullptr;
  std::size_t mmap_len = 0;
  std::vector<id<MTLBuffer>> windows;
  std::vector<id<MTLBuffer>> straddle_bufs;
};

struct UnivGpuLinear {
  BufRef w, s, b;
  std::uint32_t rows = 0, cols = 0, bits = 0, gs = 64, ggml_type = 0;
  bool is_f16 = false, is_ggml = false, present = false;
};

struct UnivGpuNorm {
  BufRef buf;
  bool is_f16 = false, present = false;
};

struct UnivGpuLayer {
  UnivGpuNorm input_norm, post_attn_norm, pre_ffn_norm, post_ffn_norm;
  UnivGpuLinear q_proj, k_proj, v_proj, o_proj, attn_gate_proj;
  UnivGpuNorm q_norm, k_norm;
  UnivGpuLinear gate_proj, up_proj, down_proj;
  float rope_theta = 500000.0f;
  std::uint32_t sliding_window = 0;
  bool is_sliding = false, has_rope = true;
};

struct UnivKvLayer {
  id<MTLBuffer> k_buf = nil;
  id<MTLBuffer> v_buf = nil;
  std::uint32_t cap = 0;
  bool is_sliding = false;
};

struct UnivSessionSlot {
  std::uint32_t slot_id = 0;
  std::vector<UnivKvLayer> kv_caches;
  std::uint32_t kv_pos = 0;
  bool has_df_ring = false;
  std::vector<id<MTLBuffer>> df_ring_k;
  std::vector<id<MTLBuffer>> df_ring_v;
  std::uint32_t df_ctx_len = 0;
  std::uint32_t df_write_head = 0;
  std::int32_t df_ctx_pos = 0;
  UnivVocabWindow vocab_win;
};

struct UnivDfGpuLayer {
  UnivGpuNorm input_norm, post_attn_norm;
  UnivGpuLinear q_proj, k_proj, v_proj, o_proj;
  UnivGpuNorm q_norm, k_norm;
  UnivGpuLinear gate_proj, up_proj, down_proj;
  bool has_attn_conv = false;
  id<MTLBuffer> attn_conv_base_s0 = nil, attn_conv_base_s1 = nil;
  UnivGpuLinear attn_conv_proj;
  bool has_mlp_conv = false;
  id<MTLBuffer> mlp_conv_base_s0 = nil, mlp_conv_base_s1 = nil;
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
  std::uint32_t num_layers = 0, n_q = 0, n_kv = 0, head_dim = 128;
  std::uint32_t hidden_size = 0, inter_size = 0, block_size = 16;
  std::uint32_t mask_token_id = 0, max_ctx = 2048, conv_taps = 2, conv_group_size = 16;
  float rope_theta = 500000.0f, rms_eps = 1e-5f;
  std::vector<std::uint32_t> target_layer_ids;
  UnivGpuLinear fc;
  UnivGpuNorm hidden_norm, final_norm;
  bool has_selector = false;
  std::uint32_t selector_rank = 0, selector_top_k = 16;
  UnivGpuLinear selector_hidden_proj;
  BufRef selector_pred_cb, selector_succ_cb;
  bool selector_cb_is_f16 = false;
  std::vector<UnivDfGpuLayer> layers;
  id<MTLBuffer> tap_buf = nil;
  std::uint32_t tap_cap = 0, last_tap_tokens = 0;
  UnivTree tree;
  std::int32_t last_tap_start_pos = 0;
  // 3-stage `draft_ahead` persistent state & GPU buffers:
  id<MTLBuffer> ahead_hidden_buf = nil;
  id<MTLBuffer> ahead_state_buf = nil;
  id<MTLBuffer> accept_res_buf = nil;
  bool ahead_pending = false;
  std::uint32_t ahead_slot_id = 0, ahead_anchor = 0, ahead_kv_pos = 0, ahead_block = 0;
  // Batched speculative verify tap metadata (`B <= 32`, `M_tot <= 64`):
  bool batch_taps_valid = false;
  std::uint32_t batch_tap_B = 0u;
  std::uint32_t batch_tap_slot_id[kUnivMaxBatchSlots] = {};
  std::uint32_t batch_tap_row_off[kUnivMaxBatchSlots] = {};
  std::uint32_t batch_tap_lens[kUnivMaxBatchSlots] = {};
  std::uint32_t batch_tap_pos_base[kUnivMaxBatchSlots] = {};
};

struct UnivPsos {
  id<MTLComputePipelineState> embed = nil, embed_ggml = nil, rmsnorm = nil, post_res_prenorm = nil;
  id<MTLComputePipelineState> qk_prep = nil, gated_elem = nil, tap_copy = nil, logits_f32 = nil;
  id<MTLComputePipelineState> kv_path_commit = nil, kv_path_commit_indirect = nil;
  id<MTLComputePipelineState> attn_split = nil, attn_gqa_m1 = nil, attn_mma = nil;
  id<MTLComputePipelineState> attn_prefill = nil, attn_prefill_bq32 = nil, attn_reduce = nil;
  id<MTLComputePipelineState> attn_plan_splits = nil, attn_gqa_m1_indirect = nil, attn_reduce_indirect = nil;
  id<MTLComputePipelineState> df_embed = nil, df_embed_ggml = nil, df_rmsnorm = nil, df_add = nil, df_conv = nil;
  id<MTLComputePipelineState> df_ctx_scatter = nil, df_qk_prep = nil;
  id<MTLComputePipelineState> df_ring_attn = nil, df_ring_attn_mma = nil;
  id<MTLComputePipelineState> df_topk16_s1 = nil, df_topk16_s2 = nil, df_pair_scores = nil;
  id<MTLComputePipelineState> accept_tree_greedy = nil, accept_chain_sampled = nil, df_ahead_prep = nil;
  id<MTLComputePipelineState> df_gather_taps = nil, df_gather_taps_indirect = nil;
  id<MTLComputePipelineState> df_ctx_kv_scatter_indirect = nil, df_embed_indirect = nil, df_embed_ggml_indirect = nil;
  id<MTLComputePipelineState> df_qk_prep_indirect = nil, df_ring_attn_mma_indirect = nil;
};

struct UnivTreeKickCfg {
  std::uint32_t remaining_budget = 16u;
  std::uint32_t n_eos = 0u;
  std::uint32_t eos_ids[4] = {};
  std::uint32_t draft_block_size = 16u;
  bool sampled_chain = false;
  UnivTreeKickOut* out = nullptr;
};

struct UnivSampleCfg {
  const GpuSampleRowDesc* rows = nullptr;
  std::uint32_t num_rows = 0u;
  BufRef penalty_words{};
  std::uint32_t penalty_stride = 0u;
  BufRef constraint_mask{};
  std::uint32_t mask_words_per_row = 0u;
  UnivSampleOut* out = nullptr;
};

struct AneTrial;
double logit_kl(const std::vector<float>& p, const std::vector<float>& q);
struct SplashFfn;
struct SplashCheck;
struct UnivInitDesc;
struct UnivEngineImpl {
  ~UnivEngineImpl();

  std::mutex mu;
  bool reference_forward = false;
  std::shared_ptr<SplashFfn> splash;
  SplashCheck* splash_check = nullptr;
  void measure_splash(unsigned layer, const BufRef& full);
  void calibrate_splash(const UnivInitDesc&, const std::string& cache);
  void observe_splash(double seconds);
  bool splash_ffn(unsigned layer, const BufRef& norm, const BufRef& px, const BufRef& pu,
                  const BufRef& gate, const BufRef& up, const BufRef& out);
  AneTrial* ane_trial = nullptr; // Only set under mu during an isolated comparison.
  void split_up(const UnivGpuLayer&, const BufRef& norm, const BufRef& px, const BufRef& pu,
                const BufRef& gate, const BufRef& up);
  std::uint32_t hidden_size = 0, intermediate_size = 0, vocab_size = 0, num_layers = 0;
  std::uint32_t num_heads = 0, num_kv_heads = 0, head_dim = 128;
  float rms_norm_eps = 1e-5f, post_norm_eps = 1e-8f, attn_scale = 0.08838835f;
  float qk_scale_factor = 1.0f, embed_scale = 1.0f, output_multiplier = 1.0f, final_logit_softcap = 0.0f;
  bool norm_embed_weightless = false, layer_norms_zero_centered = false, final_norm_zero_centered = false;
  std::uint32_t qk_norm_mode = 0;
  bool use_gelu_tanh = false, interleaved_rope = false;
  std::uint32_t kv_mode = 2; // 0=BF16, 1=TQ4 sym, 2=q4_gs32_zpf16 asym
  bool has_sliding_layers = false;
  std::uint32_t sliding_slack = 1024;

  std::vector<UnivShardMap> shards;
  std::vector<id<MTLBuffer>> owned_bufs;
  UnivGpuLinear embed_tokens, lm_head;
  UnivGpuNorm final_norm;
  std::vector<UnivGpuLayer> layers;

  std::unordered_map<std::uint32_t, std::unique_ptr<UnivSessionSlot>> slots;
  std::uint32_t active_slot_id = 0, next_slot_id = 1;

  UnivDFlashState dflash;
  UnivPsos psos;
  std::unique_ptr<OxilCommandStream> stream;
  std::unique_ptr<OxilArena> arena;
  std::unique_ptr<OxilCommandStream> stream_tail;
  std::unique_ptr<OxilArena> tail_arena;
  OxilBatchResidency res_cache;
  bool prefer_metal4 = false;
  std::string metal4_fallback_reason = "none";
  std::uint32_t min_nocopy_align = 16u;

  inline std::uint32_t layer_kv_mode(const UnivGpuLayer& ly) const {
    const bool swa_bf16 = (kv_mode == 0u) ||
        (OxilContext::instance().caps().recommended_working_set_bytes >= (26ULL << 30));
    return (ly.is_sliding && swa_bf16) ? 0u : kv_mode;
  }

  id<MTLBuffer> attn_partial_out = nil, attn_partial_m = nil, attn_partial_l = nil;
  std::uint32_t attn_partial_cap_splits = 0, attn_partial_cap_m = 0;
  id<MTLBuffer> batch_lanes_buf = nil;
  std::size_t batch_lanes_cap = 0;
  id<MTLBuffer> tok_ids_buf = nil, logits_bf16_buf = nil, logits_f32_buf = nil;
  std::uint32_t tok_ids_cap = 0, logits_cap_rows = 0;
  id<MTLBuffer> sample_pen_buf = nil, sample_mask_buf = nil;
  id<MTLBuffer> ggml_tile_w_buf = nil, ggml_tile_y_buf = nil;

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
  void ensure_batch_lanes_buf(std::size_t bytes);
  void ensure_tok_buf(std::uint32_t m);
  void ensure_tap_buf(std::uint32_t m);
  void ensure_logits_buf(std::uint32_t rows);
  void attach_residency(bool include_dflash);
  void attach_residency_slots(
      UnivSessionSlot* const* bslots, std::uint32_t count, bool include_dflash);
  void attach_residency_on(
      OxilCommandStream& target, UnivSessionSlot* const* bslots, std::uint32_t count, bool include_dflash);

  void drain_draft_ahead_locked();
  void finish_kick_stage1_locked(
      UnivSessionSlot& sl, const std::uint32_t* tokens, const std::int8_t* parents,
      std::uint32_t m, std::uint32_t pos_base, const BufRef& tok_ref,
      const BufRef& argmax_shared, const UnivTreeKickCfg& cfg);
  void kick_draft_ahead_tail(
      UnivSessionSlot& sl, std::uint32_t pos_base, std::uint32_t max_keep, std::uint32_t block_size);
  UnivDraftLatticeOut finish_draft_ahead_lattice(std::uint32_t anchor_id, std::uint32_t block_size);
  UnivDraftLatticeOut commit_tree_and_draft_lattice(
      const std::uint32_t* commit_idx, std::uint32_t keep, std::uint32_t anchor_id, std::uint32_t block_size);

  void run_target_forward(
      const std::uint32_t* tokens, std::uint32_t m, bool capture_taps, bool only_last_head,
      bool return_logits, float* out_logits, std::uint32_t* out_argmax,
      bool inline_scatter_taps = false, const std::int8_t* parents = nullptr,
      const UnivTreeKickCfg* kick_cfg = nullptr, const UnivSampleCfg* sample_cfg = nullptr,
      float sparse_temp = 0.0f);
  void run_batch_forward(
      UnivSessionSlot* const* bslots, const std::uint32_t* tokens, std::uint32_t B,
      bool return_logits, float* out_logits, std::uint32_t* out_argmax,
      const UnivSampleCfg* sample_cfg = nullptr);
  void run_batch_spec_verify(
      UnivSessionSlot* const* bslots, const UnivBatchSpecLaneDesc* lanes, std::uint32_t B,
      const std::uint32_t* tokens, const std::int8_t* parents, std::uint32_t M_tot,
      bool capture_taps, const UnivSampleCfg& sample_cfg);
  UnivBatchDFlashOut run_batch_dflash_commit_and_draft(
      const UnivBatchDFlashLaneDesc* lanes, std::uint32_t B);
  void scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos);
  void encode_scatter_dflash_taps(std::uint32_t n_tok, std::int32_t start_pos);
  void encode_scatter_dflash_taps_ex(
      OxilCommandStream& st, OxilArena& ar, UnivSessionSlot& sl, const BufRef& tap_src,
      std::uint32_t n_tok, std::int32_t start_pos, const BufRef* ahead_state = nullptr,
      UnivJoinedKv* joined = nullptr, unsigned width = 0);
  void run_dflash_draft(std::uint32_t anchor_id, std::uint32_t block_size, std::uint32_t* out_ids);
  UnivDraftLatticeOut run_dflash_draft_lattice(std::uint32_t anchor_id, std::uint32_t block_size,
                                              bool build_tree = false);
  void run_dflash_commit_and_draft(
      std::uint32_t n_accepted, std::uint32_t anchor_id, std::uint32_t block_size, std::uint32_t* out_ids);
};

UnivEngineImpl& require_univ_engine(std::uint64_t handle);
void encode_univ_tree(UnivEngineImpl& eng, unsigned anchor, unsigned width);
void read_univ_tree(UnivEngineImpl& eng, unsigned anchor, unsigned width);
void compact_univ_tree(UnivEngineImpl& eng, unsigned count);
void compile_univ_psos(UnivEngineImpl& eng);
void warmup_univ_engine(UnivEngineImpl& eng);
std::uint32_t univ_choose_attn_splits(
    std::uint32_t m, std::uint32_t n_q, std::uint32_t n_kv, std::uint32_t span, std::uint32_t mode);

bool pack_univ_tree(
    const std::int8_t* parents, std::uint32_t m,
    std::uint32_t depth_packed[2], std::uint32_t tree_mask_packed[8]);
void encode_univ_linear(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const UnivGpuLinear& lin,
    const BufRef& y, std::uint32_t m, const BufRef* prescaled_x = nullptr,
    const BufRef* prescaled_unscale = nullptr, std::uint32_t out_n = 0u,
    std::uint32_t prefix_rows = 0u, std::uint32_t tail_start = 0u);
void encode_univ_qkvg_multi4(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const UnivGpuLayer& ly,
    const BufRef& q_buf, const BufRef& k_buf, const BufRef& v_buf, const BufRef& attn_gate,
    std::uint32_t m, const BufRef* prescaled_x = nullptr, const BufRef* prescaled_unscale = nullptr);
void encode_kv_path_commit(
    OxilCommandStream& stream, const UnivEngineImpl& eng, const UnivSessionSlot& sl,
    std::uint32_t pos_base, const std::uint32_t* commit_idx, std::uint32_t keep);
void encode_kv_path_commit_indirect(
    OxilCommandStream& stream, const UnivEngineImpl& eng, const UnivSessionSlot& sl,
    const BufRef& ahead_state, std::uint32_t pos_base, bool use_state_pos);

struct UnivLinearDesc;
struct UnivBufDesc;
bool univ_dflash_auto_quant_enabled() noexcept;
bool try_quantize_univ_dflash_linear(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivLinearDesc& d,
    UnivGpuLinear& out);
bool try_map_univ_fp8_linear(
    std::vector<UnivShardMap>& shards,
    id<MTLDevice> dev,
    const UnivLinearDesc& d,
    UnivGpuLinear& out);
UnivGpuLinear finish_univ_ggml_linear(
    UnivEngineImpl& eng, id<MTLDevice> dev, const UnivLinearDesc& d, const BufRef& w_ref);
UnivGpuNorm map_univ_f32_norm_to_bf16(
    std::vector<UnivShardMap>& shards, id<MTLDevice> dev, const UnivBufDesc& d, std::uint32_t elems);
void univ_compile_ggml_embed_psos(UnivEngineImpl& eng);
void encode_univ_ggml_linear(
    OxilCommandStream& stream, OxilArena& arena, const BufRef& x, const UnivGpuLinear& lin,
    const BufRef& y, std::uint32_t m, const BufRef* prescaled_x, const BufRef* prescaled_unscale);
void encode_univ_embed(
    OxilCommandStream& stream, const UnivEngineImpl& eng, const BufRef& tok_ref,
    const BufRef& out_h, std::uint32_t m);
void encode_univ_df_embed(
    OxilCommandStream& stream, const UnivEngineImpl& eng, std::uint32_t anchor_id,
    std::uint32_t block_size, const BufRef& dst, const BufRef* ahead_state = nullptr);

bool univ_use_dflash_selector(const UnivEngineImpl& eng, std::uint32_t S);
void encode_dflash_layers(
    OxilCommandStream& stream, OxilArena& arena, UnivEngineImpl& eng, UnivSessionSlot& sl,
    std::uint32_t anchor_id, std::uint32_t B, const BufRef& out_normed_tail,
    const BufRef* ahead_state = nullptr, bool fuse_head_prescale = false,
    BufRef* out_x_mma = nullptr, BufRef* out_x_unscale = nullptr, const UnivJoinedKv* joined = nullptr);
void encode_dflash_head_and_select(
    OxilCommandStream& stream, OxilArena& arena, UnivEngineImpl& eng, const BufRef& normed_tail,
    std::uint32_t anchor_id, std::uint32_t B, std::uint32_t out_n, std::uint32_t prefix_rows,
    std::uint32_t tail_start, const BufRef& argmax_shared,
    const BufRef* prescaled_x = nullptr, const BufRef* prescaled_unscale = nullptr);
UnivDraftLatticeOut read_dflash_lattice_out(UnivEngineImpl& eng, std::uint32_t B);

#endif

}  // namespace oxil::metal
