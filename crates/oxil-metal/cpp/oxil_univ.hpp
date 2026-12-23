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
struct UnivVerification;
UnivVerification oxil_metal_univ_verify(std::uint64_t handle, rust::Slice<const std::uint32_t> draft,
    rust::Slice<float> logits, bool tree, float sparse_temp);
void oxil_metal_univ_select_leaf(std::uint64_t handle, std::uint32_t leaf);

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
std::uint32_t oxil_metal_univ_prefill_chunk(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> token_ids,
    bool capture_taps,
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
bool oxil_metal_univ_adaptive_block(std::uint64_t handle);
void oxil_metal_univ_dflash_commit(std::uint64_t handle, std::uint32_t n_accepted);

// Multi-slot HotSessionPool & continuous batching (`B = 1..32`) entrypoints.
std::uint32_t oxil_metal_univ_slot_create(
    std::uint64_t handle, std::uint32_t initial_kv_cap, bool with_dflash);
void oxil_metal_univ_slot_destroy(std::uint64_t handle, std::uint32_t slot_id);
void oxil_metal_univ_slot_bind(std::uint64_t handle, std::uint32_t slot_id);
std::uint32_t oxil_metal_univ_slot_active(std::uint64_t handle);
std::uint32_t oxil_metal_univ_slot_kv_pos(std::uint64_t handle, std::uint32_t slot_id);
std::uint64_t oxil_metal_univ_slot_mem_bytes(std::uint64_t handle, std::uint32_t slot_id);
void oxil_metal_univ_slot_reset(std::uint64_t handle, std::uint32_t slot_id);
void oxil_metal_univ_slot_truncate(
    std::uint64_t handle, std::uint32_t slot_id, std::uint32_t keep_pos);
void oxil_metal_univ_slot_reserve_kv(
    std::uint64_t handle, std::uint32_t slot_id, std::uint32_t min_cap);
bool oxil_metal_univ_slot_clone_prefix(
    std::uint64_t handle,
    std::uint32_t src_slot,
    std::uint32_t dst_slot,
    std::uint32_t prefix_tokens);
rust::Vec<std::uint32_t> oxil_metal_univ_forward_batch(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens,
    bool return_logits,
    rust::Slice<float> out_logits);

bool oxil_metal_univ_selftest();

}  // namespace oxil::metal
