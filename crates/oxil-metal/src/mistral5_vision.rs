//! Safe Rust wrapper over the standalone lazy Direct Metal 4 Mistral 5 Vision ViT encoder.
//!
//! Maps only the 2 contiguous BF16 Vision weight ranges (`3.11 GiB` in shard 3) on demand,
//! runs the 30-block Pixtral ViT + `PatchMerger` + GELU-tanh adapter entirely on Metal 4,
//! and supports explicit `evict()` (`madvise(MADV_DONTNEED)` + `munmap`) for `0 GiB` idle RAM.

use crate::{MetalError, ffi_m5::raw_m5};

pub use raw_m5::{M5VisionInitDesc, M5VisionLayerDesc};

/// Runs the standalone GPU Metal 4 Vision ViT full-pipeline parity self-test
/// (`patch_conv -> ln_pre -> 2D RoPE + Flash SDPA + SwiGLU -> pre_mm_norm -> PatchMerger -> adapter`)
/// against a pure CPU FP32 reference, returning relative L2 error (`< 5e-3`).
#[must_use]
pub fn verify_vision_vit() -> f32 {
    raw_m5::oxil_metal_m5_verify_vision_vit()
}

/// Runs the standalone GPU Metal 4 Vision ViT FP8 E4M3 + UE8M0 GEMM parity self-test
/// (`fp8_gemm_mma` + `fp8_gemm_m8`) against a pure CPU FP32 reference, returning max relative L2 error.
#[must_use]
pub fn verify_vision_vit_fp8() -> f32 {
    raw_m5::oxil_metal_m5_verify_vision_vit_fp8()
}

/// Owned handle to a lazy Direct Metal 4 Mistral 5 Vision ViT engine (`Send + Sync`, mutex-guarded in C++).
pub struct Mistral5VisionMetalEngine {
    handle: u64,
}

impl Mistral5VisionMetalEngine {
    /// Creates a lazy Vision ViT handle without mapping weights into RAM (`0 GiB` idle until first call).
    pub fn create(desc: &M5VisionInitDesc) -> Result<Self, MetalError> {
        let handle = raw_m5::oxil_metal_m5_vision_create(desc)?;
        Ok(Self { handle })
    }

    /// Maps the 2 contiguous Vision BF16 weight ranges (`3.11 GiB`) and compiles Metal 4 pipelines.
    pub fn warmup(&self) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_vision_warmup(self.handle)?;
        Ok(())
    }

    /// Releases Metal buffers + `madvise(MADV_DONTNEED)` + `munmap` (`0 GiB` idle RAM).
    pub fn evict(&self) -> Result<(), MetalError> {
        raw_m5::oxil_metal_m5_vision_evict(self.handle)?;
        Ok(())
    }

    /// Returns `true` when the Vision ViT weights are currently resident in unified GPU memory.
    pub fn is_resident(&self) -> Result<bool, MetalError> {
        Ok(raw_m5::oxil_metal_m5_vision_is_resident(self.handle)?)
    }

    /// Encodes a CLIP-normalized `[3, gh*patch_size, gw*patch_size]` FP32 image into
    /// `[(gh/2)*(gw/2) * out_dim]` raw BF16 (`u16`) visual embeddings ready for `forward_mm`.
    pub fn encode(&self, img_chw_f32: &[f32], gh: u32, gw: u32) -> Result<Vec<u16>, MetalError> {
        Ok(raw_m5::oxil_metal_m5_vision_encode(
            self.handle,
            img_chw_f32,
            gh,
            gw,
        )?)
    }
}

impl Drop for Mistral5VisionMetalEngine {
    fn drop(&mut self) {
        raw_m5::oxil_metal_m5_vision_destroy(self.handle);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m5_metal4_vision_vit_fp32_oracle_parity() {
        let rel_l2 = verify_vision_vit();
        assert!(
            rel_l2.is_finite() && rel_l2 < 5e-3,
            "Mistral 5 Vision ViT GPU-vs-CPU FP32 oracle rel L2 error too high: {rel_l2}"
        );
    }

    #[test]
    fn m5_metal4_vision_vit_fp8_fp32_oracle_parity() {
        let rel_l2 = verify_vision_vit_fp8();
        assert!(
            rel_l2.is_finite() && rel_l2 < 5e-3,
            "Mistral 5 Vision ViT FP8 GPU-vs-CPU dequant oracle rel L2 error too high: {rel_l2}"
        );
    }
}
