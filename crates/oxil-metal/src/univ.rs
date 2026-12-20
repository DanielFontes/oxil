//! Safe Rust handle to OXIL's Universal Direct Metal 4 Transformer + `DFlash2` engine.

use crate::MetalError;
use crate::ffi_univ::raw_univ;

pub use crate::ffi_univ::raw_univ::{
    UnivBufDesc, UnivDFlashDesc, UnivDFlashLayerDesc, UnivInitDesc, UnivLayerDesc, UnivLinearDesc,
};

/// Pure Direct Metal 3.1/3.2/4.0 execution engine for any standard/hybrid Transformer family
/// (`Muse Glimmer`, `Llama`, `Qwen2`, `Qwen3`, `Gemma2`, `Gemma3`, `Mistral`) with optional
/// companion `DFlash2` block-diffusion speculative decoding.
pub struct DirectUnivEngine {
    handle: u64,
    vocab_size: usize,
    has_dflash: bool,
    dflash_block_size: usize,
}

// SAFETY: Every C++ FFI entrypoint takes `&mut self` (exclusive ownership) or serializes through
// the engine's internal Metal command stream and mutex-protected handle map.
#[allow(unsafe_code)]
unsafe impl Send for DirectUnivEngine {}

impl DirectUnivEngine {
    /// Maps zero-copy safetensors shards, compiles Metal pipelines, and allocates KV caches.
    pub fn create(desc: &UnivInitDesc) -> Result<Self, MetalError> {
        let handle = raw_univ::oxil_metal_univ_create(desc)?;
        Ok(Self {
            handle,
            vocab_size: desc.vocab_size as usize,
            has_dflash: desc.dflash.enabled,
            dflash_block_size: desc.dflash.block_size as usize,
        })
    }

    /// Runs the standalone GPU math self-test (CenteredRMSNorm, WeightlessQKNorm+Scale+RoPE,
    /// SigmoidGate, SwiGLU/GeGLU, TQ4 KV pack/decode, Softcap, GroupedConv).
    #[must_use]
    pub fn selftest() -> bool {
        raw_univ::oxil_metal_univ_selftest()
    }

    /// Returns whether a companion `DFlash2` drafter is loaded and active.
    #[must_use]
    pub const fn has_dflash(&self) -> bool {
        self.has_dflash
    }

    /// Returns the configured `DFlash2` draft block size (e.g. `16` for Muse Glimmer 1.5).
    #[must_use]
    pub const fn dflash_block_size(&self) -> usize {
        self.dflash_block_size
    }

    /// Returns vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Resets KV cache position and `DFlash2` ring buffer to empty.
    pub fn reset(&mut self) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_reset(self.handle).map_err(MetalError::from)
    }

    /// Rewinds KV cache to `keep_pos` tokens (for `HotSession` prefix reuse & `Esc` rewind).
    pub fn truncate(&mut self, keep_pos: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_truncate(self.handle, keep_pos).map_err(MetalError::from)
    }

    /// Current KV cache token count.
    pub fn kv_pos(&self) -> Result<u32, MetalError> {
        raw_univ::oxil_metal_univ_kv_pos(self.handle).map_err(MetalError::from)
    }

    /// Current allocated KV cache footprint in bytes.
    pub fn kv_bytes(&self) -> Result<u64, MetalError> {
        raw_univ::oxil_metal_univ_kv_bytes(self.handle).map_err(MetalError::from)
    }

    /// Prefills `token_ids` in chunked Metal 4 command buffers and returns the greedy next token.
    /// When `out_logits` is `Some(buf)` (`buf.len() == vocab_size`), writes exact FP32 logits
    /// (including `output_multiplier` + `final_logit_softcap`) for the final prompt token.
    pub fn prefill(
        &mut self,
        token_ids: &[u32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<u32, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_prefill(self.handle, token_ids, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_prefill(self.handle, token_ids, false, &mut empty)
                .map_err(MetalError::from)
        }
    }

    /// Decodes `M = token_ids.len()` tokens in ONE Metal 3/4 command buffer (`M = 1` standard
    /// decode or `M <= 16` `DFlash2` verify). Returns `M` greedy argmax token IDs and optionally
    /// writes `M * vocab_size` FP32 logits into `out_logits`.
    pub fn decode_step(
        &mut self,
        token_ids: &[u32],
        out_logits: Option<&mut [f32]>,
    ) -> Result<Vec<u32>, MetalError> {
        if let Some(buf) = out_logits {
            raw_univ::oxil_metal_univ_decode_step(self.handle, token_ids, true, buf)
                .map_err(MetalError::from)
        } else {
            let mut empty = [];
            raw_univ::oxil_metal_univ_decode_step(self.handle, token_ids, false, &mut empty)
                .map_err(MetalError::from)
        }
    }

    /// Runs the 5-layer companion `DFlash2` drafter in ONE Metal 3/4 command buffer and returns
    /// `[anchor_id, draft_1, ..., draft_{block_size-1}]`.
    pub fn dflash_draft(
        &mut self,
        anchor_id: u32,
        block_size: u32,
    ) -> Result<Vec<u32>, MetalError> {
        raw_univ::oxil_metal_univ_dflash_draft(self.handle, anchor_id, block_size)
            .map_err(MetalError::from)
    }

    /// Commits `n_accepted` tokens from the last `decode_step`, scattering their tapped target
    /// hidden states into the `DFlash2` ring KV cache and rewinding target `kv_pos`.
    pub fn dflash_commit(&mut self, n_accepted: u32) -> Result<(), MetalError> {
        raw_univ::oxil_metal_univ_dflash_commit(self.handle, n_accepted).map_err(MetalError::from)
    }

    /// Fused single-command-buffer `dflash_commit(n_accepted)` + `dflash_draft(anchor_id, block_size)`,
    /// eliminating an entire Metal submission and CPU-GPU synchronization barrier per step.
    pub fn dflash_commit_and_draft(
        &mut self,
        n_accepted: u32,
        anchor_id: u32,
        block_size: u32,
    ) -> Result<Vec<u32>, MetalError> {
        raw_univ::oxil_metal_univ_dflash_commit_and_draft(
            self.handle,
            n_accepted,
            anchor_id,
            block_size,
        )
        .map_err(MetalError::from)
    }

    /// Hardware-optimal default `DFlash2` draft block size (`8` on Apple7/8 M1/M2 where `bm_tg=8`
    /// reads 30B weights once; `16` on Apple9/10+ M3/M4/M5/M6 where `bm_tg=16`).
    #[must_use]
    pub fn optimal_dflash_block(&self) -> usize {
        raw_univ::oxil_metal_univ_optimal_dflash_block(self.handle)
            .ok()
            .filter(|&b| b >= 2)
            .map_or(self.dflash_block_size, |b| b as usize)
    }
}

impl Drop for DirectUnivEngine {
    fn drop(&mut self) {
        if self.handle != 0 {
            raw_univ::oxil_metal_univ_destroy(self.handle);
            self.handle = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DirectUnivEngine;
    use crate::{MetalError, bench_qgemm};

    #[test]
    fn univ_metal4_shaders_and_math_selftest() {
        assert!(
            DirectUnivEngine::selftest(),
            "Universal Direct Metal 4 shaders and math selftest failed"
        );
    }

    #[test]
    fn q4_auto_dispatch_fp32_parity_all_buckets() -> Result<(), MetalError> {
        for &(label, m, n, k, gs) in &[
            ("m1_32l2r_n130_k256", 1u32, 130u32, 256u32, 64u32),
            ("m1_32l2r_n1024_k768", 1, 1_024, 768, 64),
            ("m1_2rq_n2050_k512", 1, 2_050, 512, 64),
            ("m8_wk4_n4100_k256", 5, 4_100, 256, 64),
            ("m8_4n32_n5130_k256", 5, 5_130, 256, 64),
            ("m8_yt_n16400_k256", 5, 16_400, 256, 64),
            ("m16_wn4_m11_n130", 11, 130, 256, 64),
            ("m16_yt_m16_n16400", 16, 16_400, 256, 64),
            ("m32_2x4_m19_n130", 19, 130, 256, 64),
            ("m32_2x4_m32_n192", 32, 192, 256, 64),
            ("m64_4x4_m51_n130", 51, 130, 256, 64),
            ("m64_4x4_m64_n192_g32", 64, 192, 256, 32),
        ] {
            let err = crate::verify_qgemm_parity(m, n, k, 4, gs, true, 0)?;
            assert!(err < 8e-3, "{label} parity error too high: {err}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "GPU kernel shootout on Muse Glimmer 1.5 and Qwen3-4B exact shapes"]
    fn bench_glimmer_qgemm_shootout() -> Result<(), MetalError> {
        let _ = bench_qgemm(1, 9_728, 2_560, 4, 64, 16, true, 0)?;
        let mut qwen3_sum_auto = 0.0_f64;
        let mut qwen3_sum_l12 = 0.0_f64;
        for &(label, mult, m, n, k) in &[
            ("q3 q    M=1", 36u32, 1u32, 4_096u32, 2_560u32),
            ("q3 k/v  M=1", 72, 1, 1_024, 2_560),
            ("q3 o    M=1", 36, 1, 2_560, 4_096),
            ("q3 g/u  M=1", 72, 1, 9_728, 2_560),
            ("q3 dn   M=1", 36, 1, 2_560, 9_728),
            ("q3 lm   M=1", 1, 1, 151_936, 2_560),
        ] {
            let r0 = bench_qgemm(m, n, k, 4, 64, 12, true, 0)?;
            let r3 = bench_qgemm(m, n, k, 4, 64, 12, true, 3)?;
            let r2 = if n > 100_000 {
                bench_qgemm(m, n, k, 4, 64, 12, true, 2)?.median_us
            } else {
                0.0
            };
            qwen3_sum_auto += r0.median_us * f64::from(mult);
            qwen3_sum_l12 += r3.median_us * f64::from(mult);
            eprintln!(
                "  {label} x{mult:2} | auto={:7.1}us ({:5.1} GB/s) l12={:7.1}us ({:5.1} GB/s) argmax={:7.1}us",
                r0.median_us, r0.achieved_gb_s, r3.median_us, r3.achieved_gb_s, r2
            );
        }
        eprintln!(
            "  => Qwen3-4B total QMV sum: auto={:.2} ms ({:.1} tok/s) | l12={:.2} ms ({:.1} tok/s)",
            qwen3_sum_auto / 1000.0,
            1e6 / qwen3_sum_auto,
            qwen3_sum_l12 / 1000.0,
            1e6 / qwen3_sum_l12
        );
        Ok(())
    }
}
