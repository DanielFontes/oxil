#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "rust/cxx.h"

namespace oxil::metal {

struct M5TensorRef;
struct M5LinearDesc;
struct M5ExpertDesc;
struct M5FitqExpertDesc;
struct M5BlockDesc;
struct M5MtpDesc;
struct M5EngineInitDesc;
struct M5StepOut;
struct M5DraftOut;
struct M5MemStats;

/// Compiles all Mistral 5 Metal 3/4 shaders into the persistent binary archive and runs
/// self-verification kernels for MXFP4, FP8, Q3, Wide Residual, GDP H=3, DSA, and MoE.
bool oxil_metal_m5_selftest();

/// Verifies v0.2.1 Metal 4.0 M5 NAX shader compilation (Mistral 5 + FITQ + Qwen4 MoE)
/// and exact GPU-vs-CPU parity for Mistral 5 Affine Q8/Q4 linear/lm_head & Qwen4 M=2 QMV.
void oxil_metal_verify_v021_kernels();

/// Creates a pure Direct Metal 4 Mistral 5 engine backed by zero-copy mmap'd safetensors shards.
std::uint64_t oxil_metal_m5_create(const M5EngineInitDesc& init);

/// Destroys a Mistral 5 engine and releases all Metal residency sets, caches, and mmap handles.
void oxil_metal_m5_destroy(std::uint64_t handle);

/// Resets GDP recurrent/conv states and DSA/MTP KV cache positions to 0.
void oxil_metal_m5_reset_cache(std::uint64_t handle);

/// Runs a forward pass on `tokens` (prefill T=1..256, decode T=1, or speculative verify T=1..4).
/// When `save_spec_snapshots` is true, GDP conv/ssm states are not overwritten in-place and
/// per-step snapshots are saved for `oxil_metal_m5_commit_spec`.
/// When `out_logits` is non-empty (size >= T * vocab_size or last-row vocab_size), copies FP32
/// logits to `out_logits`.
M5StepOut oxil_metal_m5_forward(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> tokens,
    bool copy_last_logits,
    bool copy_all_logits,
    bool save_spec_snapshots,
    bool sync_mtp_prefill,
    rust::Slice<float> out_logits);

/// Runs `depth` (`1..=3`) sequential MTP draft steps starting from `(first_token, last_hidden)`.
M5DraftOut oxil_metal_m5_mtp_draft(
    std::uint64_t handle,
    std::uint32_t first_token,
    std::uint32_t depth);

/// Commits `accepted_count` (`1..=L`) verified tokens from the last speculative verify step,
/// advancing GDP states, DSA KV length, and syncing the MTP KV cache with true target hidden states.
void oxil_metal_m5_commit_spec(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> accepted_tokens);

/// Fused single-CB commit of `accepted_tokens` + first MTP draft step (`T = rem + 1`) followed by
/// remaining `depth - 1` draft steps (saves 1 CB + ~1.2 GB MTP weight read every speculative step!).
M5DraftOut oxil_metal_m5_commit_spec_and_mtp_draft(
    std::uint64_t handle,
    rust::Slice<const std::uint32_t> accepted_tokens,
    std::uint32_t first_token,
    std::uint32_t depth);

/// Returns live memory and backend statistics for a Mistral 5 engine.
M5MemStats oxil_metal_m5_mem_stats(std::uint64_t handle);

/// Debug/oracle helper: copies the last forward pass's post-norm hidden state `[D]` FP32.
void oxil_metal_m5_copy_last_hidden(std::uint64_t handle, rust::Slice<float> out_hidden);

/// Verification oracle harness executing the real Mistral 5 FITQ MoE Metal 4 pipeline (`T=1,4,16`).
void oxil_metal_m5_verify_fitq_moe(
    std::uint32_t t,
    std::uint32_t num_experts,
    std::uint32_t top_k,
    std::uint32_t latent_dim,
    std::uint32_t inter_dim,
    std::uint32_t w1_code,
    std::uint32_t w2_code,
    std::uint32_t w1_rot_in,
    std::uint32_t w2_rot_in,
    bool force_mixed,
    float clamp_scale,
    rust::Slice<const std::uint16_t> x_bf16,
    rust::Slice<const std::uint32_t> topk_ids,
    rust::Slice<const float> topk_weights,
    rust::Slice<const std::uint32_t> w1_words,
    rust::Slice<const float> w1_rscale,
    rust::Slice<const std::uint32_t> w1_isign,
    rust::Slice<const std::uint32_t> w1_osign,
    rust::Slice<const std::uint32_t> w2_words,
    rust::Slice<const float> w2_rscale,
    rust::Slice<const std::uint32_t> w2_isign,
    rust::Slice<const std::uint32_t> w2_osign,
    rust::Slice<std::uint16_t> out_bf16);

}  // namespace oxil::metal
