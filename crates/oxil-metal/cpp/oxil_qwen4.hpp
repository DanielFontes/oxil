#pragma once

#include "rust/cxx.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>

#ifdef __OBJC__
#import <Metal/Metal.h>
#import "oxil_arena.hpp"
#import "oxil_context.hpp"
#import "oxil_encoder.hpp"
#endif

namespace oxil::metal {

struct DFlashLinearDesc;
struct Qwen4HcDesc;
struct Qwen4LayerDesc;
struct Qwen4PlanDesc;
struct Qwen4LayerCacheDesc;
struct Qwen4StepOut;
struct Qwen4CommitOut;

// Direct 2-CB Early-Kick Qwen4-35B-A3B decode/verify executor (`1 <= L <= 16`, linear or 2-branch tree).
Qwen4StepOut oxil_metal_qwen4_forward_step(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const std::uint32_t> tok_ids,
    std::uint32_t trunk_len,
    std::uint32_t fork_idx,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint32_t> tap_layers,
    std::uint32_t tap_mode,
    std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off,
    std::uint64_t oracle_out_buf,
    std::uint64_t oracle_out_off,
    std::uint64_t hidden_out_buf,
    std::uint64_t hidden_out_off,
    bool in_place_commit,
    bool prefer_metal4);

// 1-CB GPU commit/rollback across all 30 GDN + 1 PLE + 10 QSA layers + tap gather!
// When `sync_wait == false` on Metal 3, commits asynchronously onto the shared Metal 3 queue so the
// next Direct Metal DFlash2 / Qwen4 CB pipelines back-to-back with zero CPU-GPU bubble!
Qwen4CommitOut oxil_metal_qwen4_commit_step(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const std::uint32_t> commit_indices,
    std::uint32_t trunk_len,
    std::uint32_t fork_idx,
    std::uint64_t expected_snap_gen,
    std::uint64_t taps_out_buf,
    std::uint64_t taps_out_off,
    bool prefer_metal4,
    bool sync_wait);

// Drains any pending async Metal 3 commit CB before MLX reads target caches or taps.
void oxil_metal_qwen4_sync();

// Compiles every direct Qwen4 Metal pipeline (`BF16` and `F16`) to verify shader health.
bool oxil_metal_qwen4_selftest();

// Verifies Apple9/10 MSL compilation + H=2048 fused HC, NE=256 router/pack, and QSA Top-K paths.
void oxil_metal_verify_v018_kernels();

#ifdef __OBJC__

struct Qwen4GdnSnapRef {
  BufRef k;
  BufRef v;
  BufRef g;
  BufRef beta;
  BufRef fused;
};

struct Qwen4LastStepSnap {
  std::uint64_t gen = 0;
  std::uint32_t L = 0;
  std::uint32_t total_taps = 0;
  std::uint32_t H = 0;
  bool act_is_f16 = false;
  bool has_ple = false;
  BufRef ple_normed{};
  BufRef taps_out{};
  BufRef taps_kept{};
  std::vector<Qwen4GdnSnapRef> gdn;
  std::vector<BufRef> qsa_raw_k_idx;
};

struct Qwen4ScratchRefs {
  BufRef hc_normed, hc_raw_down, hc_mix, hc_up, hc_parts;
  BufRef inj_a, inj_b, mixed_in, branch_out, mlp_out;
  BufRef ple_kv, ple_gated, ple_normed;
  BufRef gdn_state_tmp, gdn_conv_tmp, gdn_q, gdn_out, gdn_gated;
  BufRef qsa_fused, qsa_q, qsa_q_idx, qsa_attn, qsa_gated;
  BufRef qsa_part_o, qsa_part_m, qsa_part_l, qsa_scores, qsa_page_ids, qsa_top_blks;
  BufRef moe_rlogits, moe_sh_in, moe_sh_out;
  BufRef moe_slot_info, moe_slot_w, moe_meta_s, moe_meta_b, moe_indirect, moe_act, moe_slots;
  BufRef x_mma, x_unscale, concat_tmp, taps_out, oracle_ref;
  BufRef fitq_x_rot, fitq_partial;
  BufRef fitq_moe_idx, fitq_moe_scores, fitq_moe_uexp, fitq_moe_ucnt, fitq_moe_upairs;
  BufRef fitq_moe_act_rot, fitq_moe_down, fitq_moe_sh_gu, fitq_moe_sh_act, fitq_moe_sh_out;
  BufRef fitq_moe_sh_gate;
};

struct Qwen4Runtime {
  std::mutex mu;
  std::unique_ptr<OxilArena> arena;
  std::unique_ptr<OxilCommandStream> kick_m3;
  std::unique_ptr<OxilCommandStream> body_m3;
  std::unique_ptr<OxilCommandStream> commit_m3;
  std::unique_ptr<OxilCommandStream> kick_m4;
  std::unique_ptr<OxilCommandStream> body_m4;
  std::uint64_t pinned_embed = 0;
  std::uint64_t pinned_lm = 0;
  std::uint64_t pinned_n_layers = 0;
  std::uint64_t pinned_epoch = 0;
  std::uint64_t next_snap_gen = 1;
  Qwen4LastStepSnap snap;
#if OXIL_HAS_METAL32_SDK
  id<MTLResidencySet> transient_res API_AVAILABLE(macos(15.0)) = nil;
#endif

  OxilArena& ensure_arena(std::uint64_t private_need, std::uint64_t shared_need);
  OxilCommandStream& ensure_kick(bool prefer_metal4);
  OxilCommandStream& ensure_body(bool prefer_metal4);
  OxilCommandStream& ensure_commit_m3();
  void wait_commit();
  void ensure_plan_pinned(const Qwen4PlanDesc& plan);
  void attach_transient_residency(
      OxilCommandStream& s0,
      OxilCommandStream* s1,
      rust::Slice<const Qwen4LayerCacheDesc> caches,
      std::uint64_t extra0,
      std::uint64_t extra1,
      std::uint64_t extra2,
      std::uint64_t extra3 = 0ULL);
};

enum OxilProfStage : std::uint32_t {
  kProfEmbed = 0,
  kProfPle,
  kProfHcAttn,
  kProfGdnIn,
  kProfGdnRec,
  kProfGdnOut,
  kProfQsaQkv,
  kProfQsaAttn,
  kProfQsaOut,
  kProfHcMlp,
  kProfMoeRoute,
  kProfMoeGuS,
  kProfMoeGuB,
  kProfMoeDnS,
  kProfMoeDnB,
  kProfMoeComb,
  kProfFinalHc,
  kProfLmHead,
  kProfCount
};

struct OxilStageProf {
  int mode = 0;
  double ms[kProfCount] = {};
  std::uint32_t calls[kProfCount] = {};
};

void oxil_stage_prof_mark(OxilCommandStream& s, OxilProfStage st, int min_mode = 1);

Qwen4Runtime& qwen4_runtime();
// Queries any in-flight Metal 3 async commit CB event so direct Metal DFlash2 orders strictly after it.
bool qwen4_pending_commit_event(id<MTLEvent>* ev_out, std::uint64_t* val_out) noexcept;
id<MTLComputePipelineState> get_q4_hc_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_hc_fused_pso(
    const char* fn, bool act_is_f16, std::uint32_t bd, std::uint32_t gd,
    std::uint32_t bu, std::uint32_t gu);
id<MTLComputePipelineState> get_q4_gdn_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_qsa_prep_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_qsa_select_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_qsa_attn_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_moe_pso(
    const char* fn, bool act_is_f16, std::uint32_t br, std::uint32_t gr,
    std::uint32_t bs, std::uint32_t gs);

std::uint32_t fitq_trellis_split_k(std::uint32_t n_rows, std::uint32_t k_cols);
bool oxil_metal_fitq_selftest();

void encode_q4_fitq_linear(
    OxilCommandStream& stream,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const BufRef& x_rot,
    const BufRef& partial,
    bool x_is_f16,
    bool y_is_f16,
    std::uint32_t out_n_override = 0u,
    std::uint32_t prefix_rows = 0u,
    std::uint32_t tail_start = 0u);

void encode_q4_fitq_embed(
    OxilCommandStream& stream,
    const DFlashLinearDesc& emb,
    const std::uint32_t* tok_ids,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t HC,
    const BufRef& dst,
    bool out_is_f16);

void encode_q4_fitq_moe_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L);

void encode_q4_linear(
    OxilCommandStream& stream,
    OxilArena& arena,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const Qwen4ScratchRefs& sc,
    bool x_is_f16,
    bool y_is_f16,
    bool reuse_prescaled = false,
    std::uint32_t y_stride = 0u,
    std::uint32_t y_col_off = 0u);

void encode_q4_linear_parts(
    OxilCommandStream& stream,
    OxilArena& arena,
    const rust::Vec<DFlashLinearDesc>& parts,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const Qwen4ScratchRefs& sc,
    bool x_is_f16,
    bool y_is_f16);

void encode_q4_hc_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4HcDesc& hc,
    const Qwen4ScratchRefs& sc,
    const BufRef& hyper_in,
    const BufRef* pending_branch,
    const BufRef* pending_inj,
    const BufRef& hyper_out,
    const BufRef& inj_out,
    std::uint32_t L,
    std::uint32_t H,
    std::uint32_t HC,
    float eps,
    bool act_f16,
    bool emit_updated,
    std::int32_t tap_slot,
    std::uint32_t total_taps,
    std::uint32_t tap_mode,
    std::uint32_t capture_slot);

void encode_q4_ple_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4ScratchRefs& sc,
    BufRef& cur_hyper,
    BufRef& alt_hyper,
    bool& has_pending,
    std::uint32_t L,
    std::uint32_t trunk_len,
    std::uint32_t fork_idx,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    std::uint32_t capture_slot,
    bool in_place_commit);

void encode_q4_gdn_branch(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4GdnSnapRef& gs,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    std::uint32_t trunk_len,
    std::uint32_t fork_idx,
    bool in_place_commit);

void encode_q4_qsa_branch(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const BufRef& raw_k_idx,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L,
    std::uint32_t trunk_len,
    std::uint32_t fork_idx,
    bool in_place_commit);

void encode_q4_moe_block(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4ScratchRefs& sc,
    std::uint32_t L);

#endif

}  // namespace oxil::metal
