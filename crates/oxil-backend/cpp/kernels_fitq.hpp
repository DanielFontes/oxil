#pragma once

#include <cstdint>
#include <memory>

#include "bridge.hpp"

namespace oxil::bridge {

// FITQ v1.0 / oQh v2 trellis code IDs shared across Rust and C++/Metal:
//   0 = t2   (16 u32/tile)
//   1 = t2p5 (20 u32/tile)
//   2 = t3   (24 u32/tile)
//   3 = t3p5 (28 u32/tile)
//   4 = t4   (32 u32/tile)
//   5 = t5   (40 u32/tile)
//   6 = t6   (48 u32/tile)

// Repacks canonical FITQ tile-major words (`[N/16, K/16, W]` or flat) into coalesced Metal
// column-group tile order (matching `fitq::code::repack_tile_words` bit-for-bit).
std::unique_ptr<MlxArray> op_fitq_repack_tiles(
    const MlxArray& canonical_words,
    std::int32_t n_rows,
    std::int32_t k_cols,
    std::int32_t code_id);

// Rotates input `x` (`[M, K]`, float/f16/bf16) by `diag(isign) * H_{rot_in}` (`rot_in` in
// `{1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}`), returning `(x_rot [M, K] f16, x_sum [M] f32)`
// where `x_sum[m] = sum_c float(x_rot[m, c])`.
std::unique_ptr<MlxArrayPair> op_fitq_rotate_in(
    const MlxArray& x,
    const MlxArray& isign,
    bool has_isign,
    std::int32_t rot_in);

// Decodes FITQ `int8row` lookup rows (`rscale[r] * (float(q[r, c]) - 128.0)`) into BF16.
std::unique_ptr<MlxArray> op_fitq_decode_int8row(
    const MlxArray& q,
    const MlxArray& rscale,
    const MlxArray& indices);

// Decodes FITQ `packedrow` trellis lookup rows (FITQ §5.6) into BF16.
std::unique_ptr<MlxArray> op_fitq_decode_packedrow(
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& indices,
    std::int32_t cols,
    std::int32_t code_id);

// Single-pass Weight-Outer FITQ trellis QMV for `1 <= M <= 8` (`L=1..8` DFlash2/MTP verify)
// with deterministic 2-stage split-K (`S(N, K)` independent of `M` -> 0-ULP `L=8 == L=1` parity).
std::unique_ptr<MlxArray> op_trellis_qmv(
    const MlxArray& x,
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t n_rows,
    std::int32_t k_cols,
    std::int32_t code_id,
    std::int32_t rot_in,
    std::int32_t rot_out);

// Prefill FITQ trellis GEMM (`M >= 1`, exact 16.0 KB TG SRAM `simdgroup_half8x8 -> float8x8`)
// with fused `rscale`, exact `t2/t2p5/t3` center residual, `FWHT_{rot_out}`, and `osign`.
std::unique_ptr<MlxArray> op_trellis_gemm(
    const MlxArray& x,
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t n_rows,
    std::int32_t k_cols,
    std::int32_t code_id,
    std::int32_t rot_in,
    std::int32_t rot_out);

// Single-pass Weight-Outer FITQ `plain8` QMV for `1 <= M <= 8` (0-ULP `L=8 == L=1` parity).
std::unique_ptr<MlxArray> op_fitq_plain8_qmv(
    const MlxArray& x,
    const MlxArray& q,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t rot_in,
    std::int32_t rot_out);

// Prefill FITQ `plain8` GEMM (`M >= 1`, exact 16.0 KB TG SRAM `simdgroup_half8x8 -> float8x8`).
std::unique_ptr<MlxArray> op_fitq_plain8_gemm(
    const MlxArray& x,
    const MlxArray& q,
    const MlxArray& rscale,
    const MlxArray& isign,
    bool has_isign,
    const MlxArray& osign,
    bool has_osign,
    std::int32_t rot_in,
    std::int32_t rot_out);

// Deduplicated FITQ trellis routed MoE decode (`1 <= L <= 8`, 0-ULP `L=8 == L=1`, `[:1]` views).
// Supports both homogeneous (`is_mixed == false`, `gu_code_id`/`dn_code_id` in `0..6`) and
// heterogeneous per-expert `.fitq` (`is_mixed == true`, using `*_expert_codes` and `*_word_offsets`).
// `spec` = [num_experts, top_k, norm_topk_prob, k_dim, ni_dim, n_dim,
//           gu_code_id, gu_rot_in, gu_rot_out, gu_has_isign, gu_shared_isign, gu_has_osign,
//           dn_code_id, dn_rot_in, dn_rot_out, dn_has_isign, dn_shared_isign, dn_has_osign,
//           is_mixed_gu, is_mixed_dn]
std::unique_ptr<MlxArray> op_trellis_moe_routed_decode(
    const MlxArray& x,
    const MlxArray& router_logits,
    const MlxArray& shared_out,
    const MlxArray& shared_gate_logit,
    const MlxArray& gu_words,
    const MlxArray& gu_rscale,
    const MlxArray& gu_isign,
    const MlxArray& gu_osign,
    const MlxArray& gu_expert_codes,
    const MlxArray& gu_word_offsets,
    const MlxArray& dn_words,
    const MlxArray& dn_rscale,
    const MlxArray& dn_isign,
    const MlxArray& dn_osign,
    const MlxArray& dn_expert_codes,
    const MlxArray& dn_word_offsets,
    rust::Slice<const std::int32_t> spec);

// Grouped FITQ trellis MoE prefill projection (`sorted_x [M_tot, K]`, sorted `sorted_idx [M_tot]`,
// exact 16.0 KB TG SRAM `simdgroup_half8x8 -> float8x8`, homogeneous or heterogeneous per-expert).
// `spec` = [num_experts, n_rows, k_cols, code_id, rot_in, rot_out,
//           has_isign, shared_isign, has_osign, is_mixed]
std::unique_ptr<MlxArray> op_trellis_moe_prefill(
    const MlxArray& sorted_x,
    const MlxArray& sorted_idx,
    const MlxArray& words,
    const MlxArray& rscale,
    const MlxArray& isign,
    const MlxArray& osign,
    const MlxArray& expert_codes,
    const MlxArray& word_offsets,
    rust::Slice<const std::int32_t> spec);

}  // namespace oxil::bridge
