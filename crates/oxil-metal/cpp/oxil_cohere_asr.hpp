#pragma once

#include <cstdint>
#include "rust/cxx.h"

namespace oxil::metal {

struct CohereAsrInitDesc;

/// Creates a lazy, zero-copy mmap Direct Metal 4 handle for Cohere Transcribe 2.0 Nano.
uint64_t cohere_asr_create(const CohereAsrInitDesc& desc);

/// Runs 3-stage Conv2d subsampling + 24L Conformer encoder + 4L cross-attention autoregressive
/// greedy decoder on a single normalized log-mel spectrogram `[num_frames, 128]`.
rust::Vec<uint32_t> cohere_asr_transcribe(
    uint64_t handle,
    rust::Slice<const float> mel_f32,
    uint32_t num_frames,
    rust::Slice<const uint32_t> prompt_ids,
    uint32_t max_tokens);

/// Unmaps the `912 MB` safetensors file and releases all GPU scratch buffers (`0 MiB` retained).
void cohere_asr_destroy(uint64_t handle);

} // namespace oxil::metal
