#pragma once

#include "rust/cxx.h"

#include <cstdint>

namespace oxil::metal {

struct UnivLinearDesc;
struct UnivBufDesc;
struct UnivLayerDesc;
struct UnivDFlashLayerDesc;
struct UnivDFlashDesc;
struct UnivInitDesc;

std::uint64_t oxil_metal_univ_create(const UnivInitDesc& desc);
void oxil_metal_univ_destroy(std::uint64_t handle);
void oxil_metal_univ_reset(std::uint64_t handle);
void oxil_metal_univ_truncate(std::uint64_t handle, std::uint32_t keep_pos);
std::uint32_t oxil_metal_univ_kv_pos(std::uint64_t handle);
std::uint64_t oxil_metal_univ_kv_bytes(std::uint64_t handle);
std::uint32_t oxil_metal_univ_prefill(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool return_logits,
    rust::Slice<float> out_logits);
rust::Vec<std::uint32_t> oxil_metal_univ_decode_step(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool return_logits,
    rust::Slice<float> out_logits);
rust::Vec<std::uint32_t> oxil_metal_univ_dflash_draft(
    std::uint64_t handle,
    std::uint32_t anchor_id,
    std::uint32_t block_size);
rust::Vec<std::uint32_t> oxil_metal_univ_dflash_commit_and_draft(
    std::uint64_t handle,
    std::uint32_t n_accepted,
    std::uint32_t anchor_id,
    std::uint32_t block_size);
std::uint32_t oxil_metal_univ_optimal_dflash_block(std::uint64_t handle);
void oxil_metal_univ_dflash_commit(std::uint64_t handle, std::uint32_t n_accepted);
bool oxil_metal_univ_selftest();

}  // namespace oxil::metal
