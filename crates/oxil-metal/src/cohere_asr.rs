//! Safe Rust wrapper around OXIL's lazy Direct Metal 4 Cohere Transcribe 2.0 Nano ASR engine.

use crate::MetalError;
use crate::ffi_asr::raw_asr;
pub use crate::ffi_asr::raw_asr::{CohereAsrInitDesc, CohereDecLayerDesc, CohereEncLayerDesc};

/// Owning handle to a zero-copy mmap Direct Metal 4 Cohere ASR v2 runtime.
///
/// Dropping this handle immediately unmaps `model.safetensors` and releases all GPU buffers so
/// `0 MiB` of unified memory is retained when idle.
pub struct DirectCohereAsrEngine {
    handle: u64,
}

// SAFETY: The underlying Metal command queue and buffers are exclusively owned by this handle
// and mutated only via `&mut self` (or guarded behind a Mutex by the caller).
#[allow(unsafe_code)]
unsafe impl Send for DirectCohereAsrEngine {}

impl DirectCohereAsrEngine {
    /// Maps `model.safetensors` zero-copy and compiles/fetches cached Metal 4 ASR shaders.
    pub fn create(desc: &CohereAsrInitDesc) -> Result<Self, MetalError> {
        let handle = raw_asr::cohere_asr_create(desc)?;
        Ok(Self { handle })
    }

    /// Encodes a normalized log-mel chunk `[num_frames, 128]` through the 24L Conformer and
    /// greedily decodes up to `max_tokens` output token IDs via the 4L cross-attention decoder.
    pub fn transcribe_chunk(
        &mut self,
        mel_f32: &[f32],
        num_frames: u32,
        prompt_ids: &[u32],
        max_tokens: u32,
    ) -> Result<Vec<u32>, MetalError> {
        let out = raw_asr::cohere_asr_transcribe(
            self.handle,
            mel_f32,
            num_frames,
            prompt_ids,
            max_tokens,
        )?;
        Ok(out)
    }
}

impl Drop for DirectCohereAsrEngine {
    fn drop(&mut self) {
        if self.handle != 0 {
            let _ = raw_asr::cohere_asr_destroy(self.handle);
            self.handle = 0;
        }
    }
}
