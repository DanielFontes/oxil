#pragma once

#include <cstdint>

#include "rust/cxx.h"

namespace oxil::metal {

struct M5StateLayout;

/// Allocates a new isolated `M5SessionSlot` (32 GDP states + 8 DSA KV caches + optional MTP KV).
std::uint32_t oxil_metal_m5_slot_create(std::uint64_t handle, std::uint32_t initial_kv_cap);

/// Destroys a previously allocated slot (`slot_id != 0`) and immediately releases its Metal buffers.
void oxil_metal_m5_slot_destroy(std::uint64_t handle, std::uint32_t slot_id);

/// Binds `slot_id` as the active session slot for `forward` / `mtp_draft` / `commit_spec`.
void oxil_metal_m5_slot_bind(std::uint64_t handle, std::uint32_t slot_id);

/// Returns the currently bound active `slot_id`.
std::uint32_t oxil_metal_m5_slot_active(std::uint64_t handle);

/// Returns the current DSA KV position (`kv_pos`) of `slot_id`.
std::uint32_t oxil_metal_m5_slot_kv_pos(std::uint64_t handle, std::uint32_t slot_id);

/// Returns the current MTP DSA KV position (`mtp_kv_pos`) of `slot_id`.
std::uint32_t oxil_metal_m5_slot_mtp_kv_pos(std::uint64_t handle, std::uint32_t slot_id);

/// Returns exact live GPU/unified RAM bytes owned by `slot_id` (GDP + DSA KV + MTP KV + hidden).
std::uint64_t oxil_metal_m5_slot_mem_bytes(std::uint64_t handle, std::uint32_t slot_id);

/// Resets `slot_id`'s GDP recurrent/conv states and DSA/MTP KV positions to `0`.
void oxil_metal_m5_slot_reset(std::uint64_t handle, std::uint32_t slot_id);

/// Clones `0..prefix_tokens` of DSA/MTP KV from `src_slot` into `dst_slot` (HotFork).
/// If `prefix_tokens == src.kv_pos`, also copies all 32 GDP states + `saved_hidden_buf`.
void oxil_metal_m5_slot_clone_prefix(
    std::uint64_t handle,
    std::uint32_t src_slot,
    std::uint32_t dst_slot,
    std::uint32_t prefix_tokens);

/// Returns exact byte layout of GDP snapshot & per-token DSA KV rows for NVMe `M5S1` & HYPIC.
M5StateLayout oxil_metal_m5_state_layout(std::uint64_t handle);

/// Snapshots all 32 GDP `conv_state` + `ssm_state` + `saved_hidden_buf` (`27.10 MiB`) into `out_gdp`.
void oxil_metal_m5_snapshot_gdp(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<std::uint8_t> out_gdp);

/// Restores all 32 GDP states + `saved_hidden_buf` and sets `(kv_pos, mtp_kv_pos)` (`< 0.5 ms` Esc rewind).
void oxil_metal_m5_restore_gdp(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> in_gdp,
    std::uint32_t kv_pos,
    std::uint32_t mtp_kv_pos);

/// Copies `[tok_start .. tok_start + tok_len)` of all DSA layers (+ optional MTP layer) into flat slices.
void oxil_metal_m5_slice_kv_copy(
    std::uint64_t handle,
    std::uint32_t slot_id,
    std::uint32_t tok_start,
    std::uint32_t tok_len,
    bool include_mtp,
    rust::Slice<std::uint8_t> out_kv,
    rust::Slice<std::uint8_t> out_idx);

/// Loads flat slices into `[tok_dst .. tok_dst + tok_len)` of all DSA layers (+ optional MTP layer).
/// Zero RoPE re-rotation (Mistral 5 DSA is NoPE), shared by NVMe `M5S1` cold restore & HYPIC-M5 stitch!
void oxil_metal_m5_slice_kv_load(
    std::uint64_t handle,
    std::uint32_t slot_id,
    std::uint32_t tok_dst,
    std::uint32_t tok_len,
    bool include_mtp,
    rust::Slice<const std::uint8_t> in_kv,
    rust::Slice<const std::uint8_t> in_idx);

/// Begins recording the exact H=3 GDP right-affine transition for the next chunk (skipping `seam_skip_tokens`).
void oxil_metal_m5_hypic_begin_chunk(std::uint64_t handle, std::uint32_t seam_skip_tokens);

/// Aborts an in-progress HYPIC-M5 chunk recording cleanly (on cancel/error).
void oxil_metal_m5_hypic_abort_chunk(std::uint64_t handle);

/// Snapshots selected GDP layers' `ssm_state` (`[n_layers, 24, 64, 128]` BF16) for DriftGuard `DeltaS`.
void oxil_metal_m5_snapshot_gdp_probes(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint32_t> layer_indices,
    rust::Slice<std::uint16_t> out_bf16);

/// Finalizes GDP affine recording, quantizes to scaled FP16 on GPU, and returns compact `M5H1` blob.
rust::Vec<std::uint8_t> oxil_metal_m5_hypic_finish_chunk(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> seam_probe_bytes);

/// Composes an `M5H1` GDP affine transition in-place on GPU (`S_out = S_in @ A + B`, `~0.2 ms`)
/// and restores end-of-chunk `conv_state`, `saved_hidden`, and `(new_kv_pos, new_mtp_kv_pos)`.
void oxil_metal_m5_hypic_compose_chunk(
    std::uint64_t handle,
    std::uint32_t slot_id,
    rust::Slice<const std::uint8_t> blob,
    std::uint32_t new_kv_pos,
    std::uint32_t new_mtp_kv_pos);

/// Standalone GPU Metal 4 parity self-test comparing HYPIC `S_in @ A + B` vs exact sequential GDP H=3.
float oxil_metal_m5_verify_hypic_gdp();

/// Runs a trunk-only prefill chunk (`1..=1024` tokens) skipping the wasted `lm_head` + argmax
/// while still computing `final_h`, updating GDP/DSA caches, and syncing MTP prefill.
void oxil_metal_m5_forward_no_head(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool sync_mtp_prefill);

/// Runs a multimodal forward pass substituting `mm_embeds_bf16` at every `tokens[t] == img_token_id`
/// position (in BOTH trunk `L.streams` AND `sync_mtp_prefill`), returning last argmax token ID.
std::uint32_t oxil_metal_m5_forward_mm(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    std::uint32_t img_token_id,
    rust::Slice<const std::uint16_t> mm_embeds_bf16,
    bool copy_last_logits,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits);

/// Executes one lockstep continuous-batching decode step across `B` (`1..=32`) isolated slots.
rust::Vec<std::uint32_t> oxil_metal_m5_forward_batch(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens,
    bool copy_logits,
    rust::Slice<float> out_logits);

/// Executes one shared-weight speculative MTP verify step across `B` (`1..=4`) slots x `L` (`2..=4`)
/// tokens per slot (`tokens.size() == B * L`), saving per-slot speculative GDP snapshots + hidden states
/// without advancing `kv_pos` (caller commits exact accepted lengths via `slot_bind` + `commit_spec*`).
rust::Vec<std::uint32_t> oxil_metal_m5_forward_batch_mtp(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> slot_ids,
    rust::Slice<const std::uint32_t> tokens,
    std::uint32_t verify_len,
    bool copy_logits,
    rust::Slice<float> out_logits);

/// Standalone GPU parity self-test verifying skinny `BM=8` MMA and batched GDP pipelines.
float oxil_metal_m5_verify_batch_kernels();

}  // namespace oxil::metal
