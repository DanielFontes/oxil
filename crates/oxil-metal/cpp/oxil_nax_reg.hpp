#pragma once

#include "oxil_types.hpp"

#include <cstdint>
#include <string>

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace oxil::metal {

class OxilCommandStream;
class OxilArena;

struct NaxRegBootStatus {
  bool attempted = false, passed = false;
  bool stage1_layout_ok = false, stage2_parity_ok = false, stage3_splitk_ok = false;
  std::uint32_t layout_err_mask = 0;
  float stage2_max_abs = 0.0f, stage3_max_abs = 0.0f;
  double elapsed_ms = 0.0;
  std::string detail;
};

struct M5LinearRegDesc {
  BufRef w, s, b;
  std::uint32_t out_dim = 0, in_dim = 0;
  std::uint8_t format = 0;  // 0=BF16, 1=FP8 E4M3+UE8M0, 2=Affine Q8 g64, 3=Affine Q4 g64
  bool sb_is_f16 = false;
};

struct Q4MoeChainedArgs {
  std::uint32_t L = 0, H = 0, NI = 0, NE = 0, TOPK = 0, packed_sg_mode = 0;
  std::uint32_t bits_gu_r = 4, gs_gu_r = 64, bits_gu_s = 4, gs_gu_s = 64;
  std::uint32_t bits_dn_r = 4, gs_dn_r = 64, bits_dn_s = 4, gs_dn_s = 64;
  bool act_f16 = false, gu_rt_f16 = false, gu_sh_f16 = false, dn_rt_f16 = false, dn_sh_f16 = false;
  bool norm_topk_prob = true, skip_shared = false;
  BufRef x_in, router_logits, sh_gate_in;
  BufRef rt_gu_w, rt_gu_s, rt_gu_b, sh_gu_w, sh_gu_s, sh_gu_b;
  BufRef rt_dn_w, rt_dn_s, rt_dn_b, sh_dn_w, sh_dn_s, sh_dn_b;
  BufRef slot_info, slot_w, sh_gate_out, out_slots;
  // Optional pre-allocated scratch buffers (when non-zero, avoids per-layer arena growth).
  BufRef meta_all{}, ind_args{}, sync_buf{}, act_buf{};
};

struct M5MoeChainedArgs {
  std::uint32_t T = 0, top_k = 10, latent_dim = 768, inter_dim = 4096, num_experts = 512;
  float clamp_scale = 16.0f;
  bool is_q3 = false, chained = true;
  BufRef latent_in, topk_ids, topk_weights, expert_ptrs, slot_out;
  // Optional pre-allocated scratch buffers (allows zero-arena execution on Mistral 5 scratch_buf).
  BufRef tile_desc{}, sorted_slots{}, ind_args{}, sync_buf{}, mid_buf{};
};

std::uint32_t choose_nax_reg_splits(
    std::uint32_t m, std::uint32_t n, std::uint32_t k,
    std::uint32_t gpu_cores, std::uint32_t tm = 0u) noexcept;

#ifdef __OBJC__
const NaxRegBootStatus& nax_reg_boot_status() noexcept;
NaxRegBootStatus run_nax_reg_boot_selftest(id<MTLDevice> dev);
bool oxil_nax_reg_available() noexcept;
bool oxil_nax_splitk_available() noexcept;
void nax_reg_ensure_split_buf_pinned(id<MTLDevice> dev);
bool nax_reg_qgemm_eligible(const QgemmParams& params, std::uint64_t w_off) noexcept;

void encode_qgemm_nax_reg(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x, const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, std::uint32_t splits = 0u, const BufRef* split_counters = nullptr);

void encode_qgemm_a8_nax_reg(
    OxilCommandStream& stream, OxilArena& arena,
    const BufRef& x_i8, const BufRef& x_sc, const BufRef& x_sum,
    const BufRef& w, const BufRef& s, const BufRef& b, const BufRef& y,
    const QgemmParams& params, std::uint32_t splits = 0u, const BufRef* split_counters = nullptr);

void encode_m5_linear_nax_reg(
    OxilCommandStream& stream, OxilArena* arena,
    const BufRef& x, const M5LinearRegDesc& lin, const BufRef& y,
    std::uint32_t T, bool apply_relu2, bool out_f32, float clamp_scale,
    std::uint32_t splits = 0u, const BufRef* split_counters = nullptr);

void encode_q4_moe_chained_nax(
    OxilCommandStream& stream, OxilArena* arena, const Q4MoeChainedArgs& args);

void encode_m5_moe_chained_nax(
    OxilCommandStream& stream, OxilArena* arena, const M5MoeChainedArgs& args);

void verify_v024_nax_reg_suite(id<MTLDevice> dev);
#endif

}  // namespace oxil::metal
