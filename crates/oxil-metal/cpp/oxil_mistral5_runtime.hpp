#pragma once

#include "oxil_arena.hpp"
#include "oxil_context.hpp"
#include "oxil_encoder.hpp"
#include "oxil_mistral5.hpp"
#include "oxil_mistral5_affine.hpp"
#include "oxil_ggml.hpp"

#include <cstdint>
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

struct M5MappedWindow {
  std::size_t file_start = 0;
  std::size_t file_end = 0;
  id<MTLBuffer> buf = nil;
  std::uint64_t gpu_addr = 0;
};

struct M5MappedShard {
  void* mmap_ptr = nullptr;
  std::size_t mmap_len = 0;
  std::vector<M5MappedWindow> windows;       // 2 GiB zero-copy NoCopy windows
  std::vector<id<MTLBuffer>> straddle_bufs;  // rare zero-copy NoCopy views for boundary tensors
};

struct M5ExecStage {
  std::uint32_t block_begin = 0;
  std::uint32_t block_end = 0;
  bool includes_embed = false;
  bool includes_head = false;
  std::vector<id<MTLBuffer>> weight_bufs;
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> res_set API_AVAILABLE(macos(15.0)) = nil;
#endif
};

struct M5GpuLinear {
  id<MTLBuffer> w_buf = nil;
  std::size_t w_off = 0;
  id<MTLBuffer> s_buf = nil;
  std::size_t s_off = 0;
  id<MTLBuffer> b_buf = nil;
  std::size_t b_off = 0;
  std::uint32_t out_dim = 0;
  std::uint32_t in_dim = 0;
  std::uint8_t format = 0;  // 0 = BF16, 1 = FP8 E4M3+UE8M0, 2 = Q8 g64, 3 = Q4 g64, 4 = affine
  bool sb_is_f16 = false;
  std::uint32_t meta = 0;  // format 4: bits | log2(gs) << 4 | f16 << 8
};

struct M5BufRef {
  id<MTLBuffer> buf = nil;
  std::size_t off = 0;
};

struct M5HostExpertLoc {
  const std::uint8_t* w1 = nullptr;
  const std::uint8_t* s1 = nullptr;
  const std::uint8_t* w2 = nullptr;
  const std::uint8_t* s2 = nullptr;
};

struct M5GpuBlock {
  std::uint32_t block_idx = 0;
  bool is_dsa = false;       // false = GDP, true = DSA
  std::uint8_t ffn_kind = 0; // 0 = None, 1 = Dense, 2 = ShortcutMoE
  bool use_sparse = false;
  bool has_indexer = false;
  std::uint32_t gdp_idx = 0; // index into gdp_states if !is_dsa
  std::uint32_t dsa_idx = 0; // index into dsa_caches if is_dsa

  // Wide residual + norms
  M5BufRef attn_read_logit;
  M5BufRef attn_write_logit;
  M5BufRef attn_ret_logit;
  M5BufRef attn_norm;

  // GDP projections & params
  M5GpuLinear gdp_wq, gdp_wk, gdp_wv, gdp_wo_gate, gdp_w_decay, gdp_w_beta, gdp_wo;
  M5BufRef gdp_q_conv, gdp_k_conv, gdp_v_conv, gdp_a_log, gdp_dt_bias, gdp_o_norm;

  // DSA projections & indexer
  M5GpuLinear dsa_wq, dsa_wk, dsa_wv, dsa_wo;
  M5BufRef idx_q_ln_w, idx_q_ln_b, idx_k_ln_w, idx_k_ln_b;
  M5GpuLinear idx_wq_b, idx_wk, idx_w_proj;

  // Optional FFN / Shortcut MoE
  M5BufRef ffn_read_logit;
  M5BufRef ffn_write_logit;
  M5BufRef ffn_ret_logit;
  M5BufRef ffn_norm;
  M5GpuLinear dense_w1, dense_w2;

  M5BufRef shortcut_read_logit;
  M5BufRef shortcut_norm;
  M5GpuLinear moe_gate;
  M5BufRef moe_router_bias_f32;  // [512] FP32
  M5GpuLinear moe_down, moe_up;
  M5BufRef moe_latent_norm;
  M5GpuLinear shared_w1, shared_w2;
  id<MTLBuffer> expert_ptrs_buf = nil;  // [512] M5Mxfp4ExpertPtrs / M5Q3ExpertPtrs / M5FitqExpertPtrs
  std::uint8_t expert_format = 0;       // 0 = MXFP4, 1 = Q3, 2 = FITQ (oQh v2)
  int fitq_w1_code = -1;                // 0..6 homogeneous, -1 mixed
  int fitq_w2_code = -1;
  bool fitq_shared_w1_isign = false;
  bool stream_experts_ondemand = false;
  std::vector<M5HostExpertLoc> host_mxfp4_experts;
};

struct M5GpuMtp {
  bool enabled = false;
  std::uint32_t depth = 0;
  bool is_moe = false;
  bool shortcut_moe = false;
  M5BufRef norm_e, norm_h, final_norm;
  M5GpuLinear input_proj;
  M5BufRef attn_norm, ffn_norm;
  M5GpuLinear dsa_wq, dsa_wk, dsa_wv, dsa_wo;
  M5BufRef idx_q_ln_w, idx_q_ln_b, idx_k_ln_w, idx_k_ln_b;
  M5GpuLinear idx_wq_b, idx_wk, idx_w_proj;
  M5BufRef shortcut_norm;
  M5GpuLinear moe_gate;
  M5BufRef moe_router_bias_f32;
  M5GpuLinear moe_down, moe_up;
  M5BufRef moe_latent_norm;
  M5GpuLinear shared_w1, shared_w2;
  id<MTLBuffer> expert_ptrs_buf = nil;
  std::uint8_t expert_format = 0;
  int fitq_w1_code = -1;
  int fitq_w2_code = -1;
  bool fitq_shared_w1_isign = false;
};

struct M5GdpLayerState {
  id<MTLBuffer> conv_state = nil;      // [3, 16896] BF16
  id<MTLBuffer> ssm_state = nil;       // [24, 64, 128] FP32
  id<MTLBuffer> step_conv_snap = nil;  // [4, 3, 16896] BF16 (speculative verify)
  id<MTLBuffer> spec_k_buf = nil;      // [4, 24, 3, 128] BF16 (73.7 KB, GPU commit replay)
  id<MTLBuffer> spec_v_buf = nil;      // [4, 24, 3, 64] BF16  (36.9 KB, GPU commit replay)
  id<MTLBuffer> spec_g_buf = nil;      // [4, 24] FP32         (384 B, GPU commit replay)
  id<MTLBuffer> spec_beta_buf = nil;   // [4, 24, 3] FP32      (1.15 KB, GPU commit replay)
};

struct M5DsaLayerCache {
  id<MTLBuffer> kv_buf = nil;    // [cap, 528 or 288] uint8
  id<MTLBuffer> idx_k_buf = nil; // [cap, 132] uint8
  std::uint32_t cap = 0;
};

struct Mistral5PsoTable {
  bool initialized = false;
  id<MTLComputePipelineState> embed_init = nil;
  id<MTLComputePipelineState> embed_from_id = nil;
  id<MTLComputePipelineState> wide_read_norm = nil;
  id<MTLComputePipelineState> wide_write = nil;
  id<MTLComputePipelineState> wide_write_read_norm = nil;
  id<MTLComputePipelineState> rmsnorm = nil;
  id<MTLComputePipelineState> mtp_concat_norm = nil;
  id<MTLComputePipelineState> add_bf16 = nil;
  id<MTLComputePipelineState> bf16_gemv = nil;
  id<MTLComputePipelineState> bf16_gemv_t4 = nil;
  id<MTLComputePipelineState> fp8_gemv = nil;
  id<MTLComputePipelineState> fp8_gemv_t4 = nil;
  id<MTLComputePipelineState> bf16_gemm_mma = nil;
  id<MTLComputePipelineState> fp8_gemm_mma = nil;
  id<MTLComputePipelineState> fp8_lm_head_argmax = nil;
  id<MTLComputePipelineState> bf16_lm_head_argmax = nil;
  id<MTLComputePipelineState> quant_lm_head_q3 = nil;
  id<MTLComputePipelineState> q3_lm_head_argmax = nil;
  id<MTLComputePipelineState> argmax_s1 = nil;
  id<MTLComputePipelineState> argmax_s2 = nil;
  id<MTLComputePipelineState> gdp_prep = nil;
  id<MTLComputePipelineState> gdp_prep_prefill = nil;
  id<MTLComputePipelineState> gdp_conv_commit = nil;
  id<MTLComputePipelineState> gdp_recur_h3 = nil;
  id<MTLComputePipelineState> gdp_commit_replay = nil;
  id<MTLComputePipelineState> gdp_gated_rmsnorm = nil;
  id<MTLComputePipelineState> layernorm = nil;
  id<MTLComputePipelineState> dsa_idx_k_write = nil;
  id<MTLComputePipelineState> dsa_kv_write = nil;
  id<MTLComputePipelineState> dsa_idx_scores = nil;
  id<MTLComputePipelineState> dsa_idx_scores_mma = nil;
  id<MTLComputePipelineState> dsa_topk_select = nil;
  id<MTLComputePipelineState> dsa_attn_splitk = nil;
  id<MTLComputePipelineState> dsa_attn_reduce = nil;
  id<MTLComputePipelineState> dsa_attn_mqa_prefill = nil;
  id<MTLComputePipelineState> moe_router = nil;
  id<MTLComputePipelineState> moe_w1_mxfp4 = nil;
  id<MTLComputePipelineState> moe_w2_mxfp4 = nil;
  id<MTLComputePipelineState> moe_w2_mxfp4_par = nil;
  id<MTLComputePipelineState> moe_w1_q3 = nil;
  id<MTLComputePipelineState> moe_w2_q3 = nil;
  id<MTLComputePipelineState> moe_w2_q3_par = nil;
  id<MTLComputePipelineState> moe_bucket_compact = nil;
  id<MTLComputePipelineState> moe_w1_q3_dedup = nil;
  id<MTLComputePipelineState> moe_w2_q3_dedup = nil;
  id<MTLComputePipelineState> moe_w1_mxfp4_dedup = nil;
  id<MTLComputePipelineState> moe_w2_mxfp4_dedup = nil;
  id<MTLComputePipelineState> moe_bucket_slots = nil;
  id<MTLComputePipelineState> moe_w1_mxfp4_grp = nil;
  id<MTLComputePipelineState> moe_w2_mxfp4_grp = nil;
  id<MTLComputePipelineState> moe_w1_q3_grp = nil;
  id<MTLComputePipelineState> moe_w2_q3_grp = nil;
  id<MTLComputePipelineState> moe_w2_reduce = nil;
  id<MTLComputePipelineState> moe_w2_reduce_rmsnorm = nil;
  // Continuous batching (`B = 1..32`) pointer-table GDP & skinny `BM=8` MMA pipelines
  id<MTLComputePipelineState> gdp_prep_batch = nil;
  id<MTLComputePipelineState> gdp_recur_h3_batch = nil;
  id<MTLComputePipelineState> bf16_gemm_m8 = nil;
  id<MTLComputePipelineState> fp8_gemm_m8 = nil;
  // MLX Affine Q8 / Q4 (g=64, BF16 or F16 scales/biases) trunk & lm_head pipelines
  id<MTLComputePipelineState> q8_gemv = nil;
  id<MTLComputePipelineState> q8_gemv_t4 = nil;
  id<MTLComputePipelineState> q8_gemm_m8 = nil;
  id<MTLComputePipelineState> q8_gemm_mma = nil;
  id<MTLComputePipelineState> q8_lm_head_argmax = nil;
  id<MTLComputePipelineState> q4_gemv = nil;
  id<MTLComputePipelineState> q4_gemv_t4 = nil;
  id<MTLComputePipelineState> q4_gemm_m8 = nil;
  id<MTLComputePipelineState> q4_gemm_mma = nil;
  id<MTLComputePipelineState> q4_lm_head_argmax = nil;
  // Tier 2 Apple10/M5 Metal 4.0 Hardware Neural Accelerators (`matmul2d` NAX: TM in {8,16,32,64})
  id<MTLComputePipelineState> bf16_gemm_nax = nil;
  id<MTLComputePipelineState> bf16_gemm_m32_nax = nil;
  id<MTLComputePipelineState> bf16_gemm_m16_nax = nil;
  id<MTLComputePipelineState> bf16_gemm_m8_nax = nil;
  id<MTLComputePipelineState> fp8_gemm_nax = nil;
  id<MTLComputePipelineState> fp8_gemm_m32_nax = nil;
  id<MTLComputePipelineState> fp8_gemm_m16_nax = nil;
  id<MTLComputePipelineState> fp8_gemm_m8_nax = nil;
  id<MTLComputePipelineState> q8_gemm_nax = nil;
  id<MTLComputePipelineState> q8_gemm_m32_nax = nil;
  id<MTLComputePipelineState> q8_gemm_m16_nax = nil;
  id<MTLComputePipelineState> q8_gemm_m8_nax = nil;
  id<MTLComputePipelineState> q4_gemm_nax = nil;
  id<MTLComputePipelineState> q4_gemm_m32_nax = nil;
  id<MTLComputePipelineState> q4_gemm_m16_nax = nil;
  id<MTLComputePipelineState> q4_gemm_m8_nax = nil;
  id<MTLComputePipelineState> bf16_gemm_tn128_nax = nil;
  id<MTLComputePipelineState> fp8_gemm_tn128_nax = nil;
  id<MTLComputePipelineState> q8_gemm_tn128_nax = nil;
  id<MTLComputePipelineState> q4_gemm_tn128_nax = nil;
  id<MTLComputePipelineState> moe_w1_mxfp4_grp_nax = nil;
  id<MTLComputePipelineState> moe_w2_mxfp4_grp_nax = nil;
  id<MTLComputePipelineState> moe_w1_q3_grp_nax = nil;
  id<MTLComputePipelineState> moe_w2_q3_grp_nax = nil;
  M5AffinePsos aff;
  M5GgmlPsos ggml;
};

Mistral5PsoTable& mistral5_psos();

struct Mistral5EngineImpl {
  std::mutex mu;
  // Config
  std::uint32_t dim = 3072;
  std::uint32_t hidden_dim = 12288;
  std::uint32_t vocab_size = 262144;
  std::uint32_t n_heads = 16;
  std::uint32_t head_dim = 256;
  std::uint32_t num_residuals = 3;
  std::uint32_t gdp_heads = 24;
  std::uint32_t gdp_hh = 3;
  std::uint32_t dsa_topk = 2048;
  std::uint32_t dsa_idx_heads = 4;
  std::uint32_t dsa_idx_dim = 128;
  std::uint32_t moe_num_experts = 512;
  std::uint32_t moe_top_k = 10;
  std::uint32_t moe_latent_dim = 768;
  std::uint32_t moe_inter_dim = 4096;
  std::uint32_t kv_mode = 0;  // 0 = FP8 (528 B/row), 1 = TQ4 (288 B/row)
  bool has_gdp_lower_bound = false;
  float gdp_lower_bound = -20.0f;
  bool moe_bias_on_score = true;
  float norm_eps = 1e-5f;
  float dsa_ln_eps = 1e-6f;
  float relu2_clamp = 16.0f;
  float wide_max_forget = 0.1f;
  float moe_routed_scale = 3.16f;

  // Mapped shard buffers (zero-copy mmap NoCopy MTLBuffers)
  std::vector<M5MappedShard> shards;
  // Owned converted buffers (FP8 packed trunk weights + small-tensor slabs + expert ptr tables)
  std::vector<id<MTLBuffer>> owned_weight_bufs;
  std::size_t small_slab_cursor = 0;
  id<MTLBuffer> active_small_slab = nil;
  id<MTLBuffer> ggml_tile_w_buf = nil;
  id<MTLBuffer> ggml_tile_y_buf = nil;
  std::uint64_t owned_weight_bytes = 0;
  std::uint64_t mapped_shard_bytes = 0;

  // Model weights
  std::uint32_t tok_emb_shard = 0;
  std::size_t tok_emb_file_off = 0;
  std::uint32_t tok_emb_bits = 0;  // 0 = BF16, 16 = F16, 8 = Affine Q8, 4 = Affine Q4
  std::uint32_t tok_emb_gs = 64;
  bool tok_emb_sb_f16 = false;
  std::uint32_t tok_emb_s_shard = 0;
  std::size_t tok_emb_s_off = 0;
  std::uint32_t tok_emb_b_shard = 0;
  std::size_t tok_emb_b_off = 0;
  M5BufRef tok_embeddings;
  M5BufRef tok_emb_s_ref;
  M5BufRef tok_emb_b_ref;
  bool tok_emb_gpu_ready = false;
  M5BufRef wide_readout_logit;
  M5BufRef final_norm;
  M5GpuLinear lm_head;
  // Lossless Q3 full-vocab draft shadow of `lm_head` (~336 MiB, attached ONLY to `mtp_res_set`).
  id<MTLBuffer> draft_lm_q3_w = nil;
  id<MTLBuffer> draft_lm_q3_s = nil;
  id<MTLBuffer> draft_lm_q3_b = nil;
  bool draft_lm_q3_ready = false;
  std::vector<M5GpuBlock> blocks;
  M5GpuMtp mtp;

  // Per-session isolated recurrent + KV cache slot bank (unified for HotSessionPool & Batching B=1..32)
  std::uint32_t num_gdp_layers = 0;
  std::uint32_t num_dsa_layers = 0;
  std::unordered_map<std::uint32_t, std::unique_ptr<struct M5SessionSlot>> slots;
  std::uint32_t active_slot_id = 0;
  std::uint32_t next_slot_id = 1;
  std::uint32_t mtp_recent_high_tok = 0;

  // On-demand expert staging for overflow MXFP4 layers on 64 GB Macs (zero SSD thrashing!)
  id<MTLBuffer> staged_experts_buf = nil;
  std::size_t staged_experts_cap = 0;   // capacity in number of experts
  id<MTLBuffer> staged_eptrs_buf = nil; // [512] M5Mxfp4ExpertPtrs

  // Shared step-transient buffers (reused across slots on single stream)
  id<MTLBuffer> tok_id_buf = nil;        // [512] uint32
  id<MTLBuffer> logits_buf = nil;        // [4, vocab_size] FP32
  id<MTLBuffer> argmax_v_buf = nil;      // [4, 256] FP32
  id<MTLBuffer> argmax_i_buf = nil;      // [4, 256] uint32
  id<MTLBuffer> argmax_out_buf = nil;    // [4] uint32

  // Activation scratch arena (reused across all layers & steps, resized on T change)
  id<MTLBuffer> scratch_buf = nil;
  std::size_t scratch_cap = 0;
  // Dynamic DSA score scratch [T, total_kv] FP32 for long context (> 2048)
  id<MTLBuffer> dsa_scores_buf = nil;
  std::size_t dsa_scores_cap = 0;

  // Lazy HYPIC-M5 GDP affine transition buffers (0 B until first HYPIC record/compose!)
  id<MTLBuffer> hypic_a_buf = nil;
  id<MTLBuffer> hypic_b_buf = nil;
  id<MTLBuffer> hypic_a_f16_buf = nil;
  id<MTLBuffer> hypic_b_f16_buf = nil;
  id<MTLBuffer> hypic_a_scales_buf = nil;
  id<MTLBuffer> hypic_b_scales_buf = nil;
  id<MTLBuffer> hypic_seam_probe_buf = nil;
  bool hypic_recording = false;
  bool hypic_seam_probe_captured = false;
  std::uint32_t hypic_slot_id = 0;
  std::uint32_t hypic_seam_skip = 0;
  std::uint32_t hypic_skip_remaining = 0;

  // Lazy continuous-batching (`B = 1..32`) per-layer GDP state pointer tables (`[32, 32]` u64)
  id<MTLBuffer> batch_gdp_conv_ptrs_buf = nil;
  id<MTLBuffer> batch_gdp_ssm_ptrs_buf = nil;

  // Dedicated Metal 4 / Metal 3 command stream + 3-tier split residency sets:
  //   Tier 1: `stages[si].res_set` & `mtp_res_set` (immutable weights, committed ONCE!)
  //   Tier 2: `scratch_res_set` (scratch / logits / argmax / uniform ring)
  //   Tier 3: `slot_bucket_res_set[slot_id & 7]` (<= 8 buckets -> <= 10 sets/CB even at B=32!)
  static constexpr std::size_t kSlotResBuckets = 8u;
  std::unique_ptr<OxilCommandStream> stream;
  bool use_metal4 = false;
  std::vector<M5ExecStage> stages;
  std::vector<id<MTLBuffer>> mtp_weight_bufs;
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> mtp_res_set API_AVAILABLE(macos(15.0)) = nil;
  id<MTLResidencySet> scratch_res_set API_AVAILABLE(macos(15.0)) = nil;
  id<MTLResidencySet> slot_bucket_res_set[kSlotResBuckets] API_AVAILABLE(macos(15.0)) = {};
  bool weights_res_dirty = true;
  bool stage0_res_requested = false;
  bool mtp_res_requested = false;
  bool engine_res_dirty = true;
  bool scratch_res_requested = false;
  std::uint64_t last_stream_res_gen = 0;
  bool slot_bucket_dirty[kSlotResBuckets] = {true, true, true, true, true, true, true, true};
#endif

  ~Mistral5EngineImpl();
  M5SessionSlot& active_slot();
  const M5SessionSlot& active_slot() const;
  M5SessionSlot& require_slot(std::uint32_t slot_id);
  void ensure_slot_kv_capacity(M5SessionSlot& slot, std::uint32_t needed_pos, bool include_mtp);
  void ensure_kv_capacity(std::uint32_t needed_pos, bool include_mtp);
  void ensure_scratch(std::uint32_t T, std::uint32_t total_kv);
  void mark_slot_bucket_dirty(std::uint32_t slot_id);
  void clear_slot_bucket(std::uint32_t slot_id);
  void sync_residency_and_attach_stage(OxilCommandStream& s, std::size_t stage_idx);
  void sync_residency_and_attach_stage_slots(
      OxilCommandStream& s, std::size_t stage_idx,
      const std::uint32_t* slot_ids, std::size_t n_slots);
  void sync_residency_and_attach_mtp(OxilCommandStream& s);
};

// Isolated per-session recurrent + DSA KV + MTP KV + hidden state bank.
struct M5SessionSlot {
  std::uint32_t slot_id = 0;
  std::vector<M5GdpLayerState> gdp_states;
  std::vector<M5DsaLayerCache> dsa_caches;
  M5DsaLayerCache mtp_dsa_cache;
  std::uint32_t kv_pos = 0;
  std::uint32_t mtp_kv_pos = 0;
  std::uint32_t last_spec_len = 0;
  bool mtp_step0_synced = false;
  id<MTLBuffer> last_hidden_buf = nil;   // [4, dim] BF16
  id<MTLBuffer> saved_hidden_buf = nil;  // [1, dim] BF16
  id<MTLBuffer> mtp_work_hidden = nil;   // [4, dim] BF16
};

std::unique_ptr<M5SessionSlot> m5_alloc_session_slot(
    Mistral5EngineImpl& eng, std::uint32_t slot_id, std::uint32_t initial_kv_cap);

// Scratch memory layout inside `eng.scratch_buf` for one forward pass of `T` tokens.
struct M5ScratchLayout {
  std::size_t streams;
  std::size_t norm1;
  std::size_t norm2;
  std::size_t upd1;
  std::size_t upd2;
  std::size_t final_h_prev;
  std::size_t final_h;
  std::size_t ws0, ws1, ws2, ws3, ws4, ws5, ws6, ws7, ws8, ws9, ws10, ws11, ws12;
  // Compact expert-dedup metadata (used for T = 2..15 & FITQ/Batching).
  std::size_t dedup_eids, dedup_offs, dedup_slots, dedup_ind;
  // FITQ input-rotation scratch & T=1 split-K accumulation buffer.
  std::size_t fitq_rot, fitq_splitk;
  // Dedicated non-aliasing Shortcut MoE scratch for concurrent MoE || Mixer execution (T <= 4).
  std::size_t mws_gate, mws_lat, mws_ids, mws_w, mws_mid, mws_slot_out, mws_routed, mws_routed_norm;
  std::size_t total_bytes;
};

Mistral5EngineImpl* lookup_m5_engine(std::uint64_t handle);

// Zero-copy window + small-tensor slab resolvers & stage partitioner (`oxil_mistral5_residency.mm`)
M5BufRef m5_resolve_buf_ref(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5TensorRef& r,
    std::size_t byte_len,
    std::vector<id<MTLBuffer>>& used_bufs);

std::uint64_t m5_resolve_nocopy_gpu_addr(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    std::uint32_t shard_idx,
    std::uint64_t byte_offset,
    std::size_t byte_len,
    std::vector<id<MTLBuffer>>& used_bufs);

id<MTLBuffer> m5_build_fitq_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5FitqExpertDesc>& experts,
    std::vector<id<MTLBuffer>>& used_bufs,
    int& out_w1_code,
    int& out_w2_code,
    bool& out_shared_w1_isign);

void m5_encode_fitq_moe_routed_tail(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& up, const M5BufRef& latent_norm,
    id<MTLBuffer> expert_ptrs_buf, int w1_code, int w2_code, bool shared_w1_isign,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off,
    const M5ScratchLayout& L,
    std::uint32_t T);

struct M5FitqBasePsos {
  id<MTLComputePipelineState> rot_pairs = nil;
  id<MTLComputePipelineState> rot_pairs_sm = nil;
};

struct M5FitqExecPsos {
  id<MTLComputePipelineState> w1 = nil;
  id<MTLComputePipelineState> w2 = nil;
};

const M5FitqBasePsos& m5_fitq_base_psos();
const M5FitqExecPsos& m5_fitq_exec_psos(int code_or_mixed, int mode);

struct M5DsaMoeConcDesc {
  bool is_mtp = false;
  bool has_indexer = true;
  bool use_sparse = true;
  const M5GpuLinear& dsa_wq;
  const M5GpuLinear& dsa_wk;
  const M5GpuLinear& dsa_wv;
  const M5GpuLinear& dsa_wo;
  const M5BufRef& idx_q_ln_w;
  const M5BufRef& idx_q_ln_b;
  const M5BufRef& idx_k_ln_w;
  const M5BufRef& idx_k_ln_b;
  const M5GpuLinear& idx_wq_b;
  const M5GpuLinear& idx_wk;
  const M5GpuLinear& idx_w_proj;
  const M5DsaLayerCache& cache;
  const M5BufRef& attn_write_logit;
  const M5BufRef& attn_ret_logit;
  const M5BufRef& ffn_read_logit;
  const M5BufRef& ffn_norm;
  const M5GpuLinear& moe_gate;
  const M5BufRef& moe_router_bias_f32;
  const M5GpuLinear& moe_down;
  const M5GpuLinear& moe_up;
  const M5BufRef& moe_latent_norm;
  const M5GpuLinear& shared_w1;
  const M5GpuLinear& shared_w2;
  id<MTLBuffer> expert_ptrs_buf = nil;
  std::uint8_t expert_format = 0;
  int fitq_w1_code = -1;
  int fitq_w2_code = -1;
  bool fitq_shared_w1_isign = false;
};

void m5_encode_dsa_and_moe_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5DsaMoeConcDesc& d,
    const M5ScratchLayout& L,
    std::uint32_t T,
    std::uint32_t pos_start);

void m5_encode_gdp_and_fitq_moe_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5GdpLayerState& st,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool save_snaps);

void m5_encode_gdp_and_moe_batch_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    M5SessionSlot* const* bslots,
    const M5ScratchLayout& L_sc,
    std::uint32_t B,
    std::uint32_t L,
    bool save_snaps);

M5GpuLinear m5_resolve_linear(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5LinearDesc& d,
    bool quantize_bf16_to_fp8,
    std::vector<id<MTLBuffer>>& used_bufs);

id<MTLBuffer> m5_build_expert_ptrs_buf(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const rust::Vec<M5ExpertDesc>& experts,
    bool is_q3,
    std::vector<id<MTLBuffer>>& used_bufs);

M5BufRef m5_build_router_bias_f32(
    Mistral5EngineImpl& eng,
    id<MTLDevice> dev,
    const M5TensorRef& r,
    std::uint32_t num_experts,
    std::vector<id<MTLBuffer>>& used_bufs);

void m5_dedup_bufs(std::vector<id<MTLBuffer>>& v);

void m5_build_stages(
    Mistral5EngineImpl& eng,
    const std::vector<std::vector<id<MTLBuffer>>>& dense_block_bufs,
    const std::vector<std::vector<id<MTLBuffer>>>& expert_block_bufs,
    const std::vector<id<MTLBuffer>>& head_bufs);

void m5_ensure_staged_experts(Mistral5EngineImpl& eng, std::size_t n_experts);

void m5_ensure_exact_scratch(
    Mistral5EngineImpl& e,
    std::uint32_t T,
    std::uint32_t total_kv,
    M5ScratchLayout& L,
    bool is_batch_decode = false);

// Helper dispatchers shared between ops/exec/selftest
void m5_init_extra_psos(Mistral5PsoTable& tbl);

void m5_fill_cpu_embeds(
    const Mistral5EngineImpl& eng,
    const std::uint32_t* tokens,
    std::uint32_t T,
    std::uint32_t tok_shift,
    const std::uint32_t* mm_pos,
    const std::uint16_t* mm_bf16,
    std::size_t mm_count,
    std::uint32_t repeat_streams,
    void* dst_bf16);

void m5_encode_linear(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf, std::size_t x_off,
    const M5GpuLinear& lin,
    id<MTLBuffer> y_buf, std::size_t y_off,
    std::uint32_t T,
    bool apply_relu2,
    bool out_f32,
    float clamp_scale);

void m5_encode_rmsnorm(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf, std::size_t x_off,
    id<MTLBuffer> res_buf, std::size_t res_off,
    const M5BufRef& w,
    id<MTLBuffer> out_buf, std::size_t out_off,
    std::uint32_t T, std::uint32_t D, bool add_res, float eps);

void m5_encode_argmax(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> logits,
    id<MTLBuffer> blk_v,
    id<MTLBuffer> blk_i,
    id<MTLBuffer> out_ids,
    std::size_t out_ids_off,
    std::uint32_t T,
    std::uint32_t V);

void m5_encode_lm_head_argmax(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    id<MTLBuffer> x_buf, std::size_t x_off,
    const M5GpuLinear& lm_head,
    id<MTLBuffer> blk_v,
    id<MTLBuffer> blk_i,
    id<MTLBuffer> out_ids,
    std::size_t out_ids_off,
    std::uint32_t T,
    std::uint32_t V_scan);

void m5_encode_gdp_and_moe_concurrent(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5GdpLayerState& st,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool save_snaps);

void m5_encode_wide_write_read_next(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& eng,
    id<MTLBuffer> sc,
    const M5ScratchLayout& L,
    const M5BufRef& write_logit,
    const M5BufRef& ret_logit,
    bool has_extra,
    std::uint32_t T,
    std::uint32_t bi,
    const M5ExecStage& st);

void m5_encode_gdp_core(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuBlock& b,
    const M5GdpLayerState& st,
    id<MTLBuffer> x_buf, std::size_t x_off,
    id<MTLBuffer> out_buf, std::size_t out_off,
    const M5ScratchLayout& L,
    std::uint32_t T,
    bool save_snaps);

void m5_encode_hypic_affine_step(
    OxilCommandStream& s,
    const Mistral5EngineImpl& e,
    std::uint32_t gdp_idx,
    const BufRef& k_ref,
    const BufRef& v_ref,
    const BufRef& g_ref,
    const BufRef& b_ref,
    std::uint32_t T,
    std::uint32_t start_t);

void m5_encode_dsa_core(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& wq, const M5GpuLinear& wk, const M5GpuLinear& wv, const M5GpuLinear& wo,
    bool has_indexer, bool use_sparse,
    const M5BufRef& iq_ln_w, const M5BufRef& iq_ln_b,
    const M5BufRef& ik_ln_w, const M5BufRef& ik_ln_b,
    const M5GpuLinear& i_wqb, const M5GpuLinear& i_wk, const M5GpuLinear& i_wproj,
    const M5DsaLayerCache& cache,
    id<MTLBuffer> x_buf, std::size_t x_off,
    id<MTLBuffer> out_buf, std::size_t out_off,
    const M5ScratchLayout& L,
    std::uint32_t T,
    std::uint32_t pos_start);

void m5_encode_moe_router_and_shared(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& gate, const M5BufRef& router_bias_f32,
    const M5GpuLinear& down,
    const M5GpuLinear& shared_w1, const M5GpuLinear& shared_w2,
    id<MTLBuffer> ffn_in_buf, std::size_t ffn_in_off,
    id<MTLBuffer> shortcut_in_buf, std::size_t shortcut_in_off,
    id<MTLBuffer> shared_out_buf, std::size_t shared_out_off,
    const M5ScratchLayout& L,
    std::uint32_t T);

void m5_encode_moe_routed_tail(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& up, const M5BufRef& latent_norm,
    id<MTLBuffer> expert_ptrs_buf, std::uint8_t expert_format, int fitq_w1_code, int fitq_w2_code,
    bool fitq_shared_w1_isign,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off,
    const M5ScratchLayout& L,
    std::uint32_t T);

void m5_encode_moe_core(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    const M5GpuLinear& gate, const M5BufRef& router_bias_f32,
    const M5GpuLinear& down, const M5GpuLinear& up, const M5BufRef& latent_norm,
    const M5GpuLinear& shared_w1, const M5GpuLinear& shared_w2,
    id<MTLBuffer> expert_ptrs_buf, std::uint8_t expert_format, int fitq_w1_code, int fitq_w2_code,
    bool fitq_shared_w1_isign,
    id<MTLBuffer> ffn_in_buf, std::size_t ffn_in_off,
    id<MTLBuffer> shortcut_in_buf, std::size_t shortcut_in_off,
    id<MTLBuffer> routed_out_buf, std::size_t routed_out_off,
    id<MTLBuffer> shared_out_buf, std::size_t shared_out_off,
    const M5ScratchLayout& L,
    std::uint32_t T);

void m5_encode_mtp_layer(
    OxilCommandStream& s,
    const Mistral5PsoTable& psos,
    const Mistral5EngineImpl& e,
    id<MTLBuffer> embed_buf, std::size_t embed_off,
    id<MTLBuffer> h_buf, std::size_t h_off,
    id<MTLBuffer> out_h_buf, std::size_t out_h_off,
    const M5ScratchLayout& L,
    std::uint32_t T,
    std::uint32_t mtp_pos_start);

// Optional calibration Hessian, activation-alignment & per-expert w2_diag collectors
// (`OXIL_M5_CAL_DUMP_DIR`, `OXIL_M5_ACT_DUMP_DIR`, `OXIL_M5_W2_DIAG_DIR`).
const char* m5_cal_dump_dir();
const char* m5_act_dump_dir();
const char* m5_w2_diag_dir();
void m5_cal_record_pre_moe(
    std::uint32_t block_idx, std::uint32_t shared_inter_dim,
    const Mistral5EngineImpl& eng, const M5ScratchLayout& L, std::uint32_t T);
void m5_cal_record_post_moe(
    std::uint32_t block_idx, std::uint8_t expert_format,
    const Mistral5EngineImpl& eng, const M5ScratchLayout& L, std::uint32_t T);
void m5_cal_record_final_h(
    const Mistral5EngineImpl& eng, const M5ScratchLayout& L, std::uint32_t T);
void m5_cal_flush_to_disk(const char* cal_dir, const char* act_dir, const char* w2_dir);

#endif

}  // namespace oxil::metal
