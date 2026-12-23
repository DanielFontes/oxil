#pragma once

#include "oxil_qwen4.hpp"
#include "rust/cxx.h"

#include <cstdint>

namespace oxil::metal {

struct Qwen4PrefillOpts;
struct Qwen4PrefillCapDesc;

// Pure Direct Metal 3/4 Qwen4 prefill chunk (`1 <= M <= 512`), 74 MiB aliased slab, 2-CB Early-Kick,
// Final-Layer Last-Token MoE Skip, optional DFlash2 taps, and zero-copy HYPIC capture.
Qwen4StepOut oxil_metal_qwen4_prefill_chunk(
    const Qwen4PlanDesc& plan,
    rust::Slice<const Qwen4LayerCacheDesc> caches,
    rust::Slice<const Qwen4PrefillCapDesc> caps,
    rust::Slice<const std::uint32_t> tok_ids,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16,
    rust::Slice<const std::uint16_t> ple_emb_inline,
    rust::Slice<const std::uint32_t> tap_layers,
    std::uint64_t taps_out_buf,
    std::uint64_t taps_out_off,
    std::uint64_t logits_out_buf,
    std::uint64_t logits_out_off,
    std::uint64_t hidden_out_buf,
    std::uint64_t hidden_out_off,
    const Qwen4PrefillOpts& opts);

// GPU-vs-CPU FP64 parity + offline MSL 4.0 NAX compile verification for all Track E prefill kernels.
void oxil_metal_verify_track_e_prefill();

// Crash-proof < 1.5 ms boot-time M5+ Track E NAX parity gates (override off via `OXIL_NO_Q4_PREFILL_NAX=1`).
bool oxil_q4_prefill_nax_gdn_ok() noexcept;
bool oxil_q4_prefill_nax_moe_ok() noexcept;

#ifdef __OBJC__

struct Qwen4LinearTmp {
  BufRef x_mma;
  BufRef x_unscale;
  BufRef a8_x;
  BufRef a8_sc;
  BufRef a8_sum;
};

// Dynamic 74 MiB aliased scratch slab layout for M = 1..512 Qwen4 prefill.
// `union_slab` and `aux_slab` are strictly disjoint across phases (PLE / HC / GDN / QSA / MoE).
struct Qwen4PrefillScratch {
  // Persistent across layer phases (~22.5 MiB at M=512, H=2048, HC=4).
  BufRef hyper_a;
  BufRef hyper_b;
  BufRef inj_a;
  BufRef inj_b;
  BufRef mixed_in;
  BufRef branch_out;
  BufRef mlp_out;
  BufRef hc_parts;    // 532 KiB for L=1 fast fused HC on final-layer skip
  BufRef taps_out;
  BufRef oracle_ref;

  // Two mutually disjoint aliased scratch slabs (~32 MiB union + ~19 MiB aux at M=512).
  BufRef union_slab;
  BufRef aux_slab;
  Qwen4LinearTmp tmp_aux;    // lives in aux_slab (for PLE, HC, GDN in_proj, MoE, LM head)
  Qwen4LinearTmp tmp_union;  // lives in union_slab (for GDN out_proj, QSA qkv_idx & o_proj)

  // PLE views (in union_slab).
  BufRef ple_kv, ple_gated, ple_normed;
  // HC views (in union_slab).
  BufRef hc_normed, hc_raw_down, hc_mix, hc_up;
  // GDN views (in union_slab + gdn_gated in aux_slab).
  BufRef gdn_fused, gdn_q, gdn_k, gdn_v, gdn_out, gdn_g, gdn_beta, gdn_sol;
  BufRef gdn_gated;
  // QSA views (fused/q/q_idx/raw_k_idx/gated in aux_slab; select buffers in union_slab).
  BufRef qsa_fused, qsa_q, qsa_q_idx, qsa_raw_k_idx, qsa_gated;
  BufRef qsa_top_blks, qsa_page_ids, qsa_scores;
  std::uint64_t qsa_scores_cap = 0ULL;
  // MoE views (in union_slab).
  BufRef moe_slots, moe_act, moe_sh_gu, moe_sh_act, moe_sh_out;
  BufRef moe_rlogits, moe_sh_in, moe_sh_gate;
  BufRef moe_topk_ids, moe_topk_w, moe_tile_descs, moe_sorted_slots, moe_indirect;

  // Compact L=1 Qwen4ScratchRefs hosted inside union_slab for Final-Layer Last-Token MoE Skip.
  Qwen4ScratchRefs l1_sc;
};

id<MTLComputePipelineState> get_q4_gdn_prefill_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_gdn_prefill_nax_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_qsa_prefill_pso(const char* fn, bool act_is_f16);
id<MTLComputePipelineState> get_q4_moe_prefill_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r);
id<MTLComputePipelineState> get_q4_moe_prefill_nax_pso(
    const char* fn, bool act_is_f16, std::uint32_t bits_r, std::uint32_t gs_r);

// Prefill linear helpers with M5/M6 A8 NAX (`M >= 48`) + Apple7/8 prescale + Apple9 table16 reuse.
void encode_q4_linear_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const DFlashLinearDesc& lin,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const Qwen4LinearTmp& tmp,
    bool x_is_f16,
    bool y_is_f16,
    bool reuse_prescaled = false,
    bool reuse_a8 = false,
    std::uint32_t y_stride = 0u,
    std::uint32_t y_col_off = 0u);

void encode_q4_linear_parts_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const rust::Vec<DFlashLinearDesc>& parts,
    const BufRef& x,
    const BufRef& y,
    std::uint32_t m,
    const Qwen4LinearTmp& tmp,
    bool x_is_f16,
    bool y_is_f16);

void encode_q4_embed_prefill(
    OxilCommandStream& stream,
    const Qwen4PlanDesc& plan,
    const BufRef& tok_ids_shared,
    std::uint32_t M,
    const BufRef& hyper_out);

void encode_q4_hc_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4HcDesc& hc,
    const Qwen4PrefillScratch& psc,
    const BufRef& hyper_in,
    const BufRef* pending_branch,
    const BufRef* pending_inj,
    const BufRef& hyper_out,
    const BufRef& inj_out,
    std::uint32_t M,
    std::uint32_t H,
    std::uint32_t HC,
    float eps,
    bool act_f16,
    bool emit_updated,
    std::int32_t tap_slot,
    std::uint32_t total_taps,
    std::uint32_t tap_mode);

void encode_q4_ple_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4PrefillScratch& psc,
    BufRef& cur_hyper,
    BufRef& alt_hyper,
    bool& has_pending,
    std::uint32_t M,
    std::uint64_t ple_emb_buf,
    std::uint64_t ple_emb_off,
    bool ple_emb_is_f16);

void encode_q4_gdn_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4PrefillCapDesc* cap,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M,
    std::uint32_t seam_tokens);

void encode_q4_qsa_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4LayerCacheDesc& lc,
    const Qwen4PrefillCapDesc* cap,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M,
    bool capture_qsa);

void encode_q4_moe_prefill(
    OxilCommandStream& stream,
    OxilArena& arena,
    const Qwen4PlanDesc& plan,
    const Qwen4LayerDesc& ly,
    const Qwen4PrefillScratch& psc,
    std::uint32_t M);

#endif

}  // namespace oxil::metal
