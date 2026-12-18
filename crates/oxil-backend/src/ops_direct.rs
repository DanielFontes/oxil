//! Safe Rust API for multi-generation Apple Silicon Metal 3 / Metal 4 capabilities,
//! detached `MTLResidencySet` residency heartbeat, and zero-copy Direct Metal execution.

use std::fmt;

use crate::MlxBackend;
use crate::error::BackendError;
use crate::ffi_direct::raw_direct;
use crate::tensor::Tensor;

/// Hardware execution tier selected automatically across Apple Silicon generations (`M1`–`M6`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuExecTier {
    /// Apple7 / Apple8 (`M1` / `M2`): Metal 3.1 contiguous affine QMV + `simdgroup_half8x8` MMA.
    Apple7_8Metal3,
    /// Apple9 (`M3` / `M4`): Metal 3.2 Dynamic Caching + native HW `bfloat` + INT-pipe `0x43004300u`.
    Apple9NativeBf16,
    /// Apple10 / Apple11 (`M5` / `M6`, macOS 26.2+): Metal 4 MPP / `NAX` Neural Accelerators.
    Apple10Metal4Mpp,
}

impl fmt::Display for GpuExecTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Apple7_8Metal3 => write!(f, "apple7-8-metal3"),
            Self::Apple9NativeBf16 => write!(f, "apple9-bf16-intpipe"),
            Self::Apple10Metal4Mpp => write!(f, "apple10-metal4-mpp-nax"),
        }
    }
}

/// Probed Apple Silicon GPU, macOS, and Metal 3 / Metal 4 runtime capabilities.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct GpuCapabilities {
    /// Metal device name (e.g. `"Apple M1 Max"`, `"Apple M4 Pro"`, `"Apple M5 Ultra"`).
    pub device_name: String,
    /// Apple GPU family number (`7` = M1, `8` = M2, `9` = M3/M4, `10` = M5, `11` = M6).
    pub apple_gpu_family: u32,
    /// GPU core count probed via IORegistry (`0` if unavailable).
    pub gpu_core_count: u32,
    /// macOS version tuple `(major, minor, patch)`.
    pub macos_version: (u32, u32, u32),
    /// Physical unified RAM in bytes.
    pub physical_memory_bytes: u64,
    /// `MTLDevice.recommendedMaxWorkingSetSize` in bytes.
    pub recommended_working_set_bytes: u64,
    /// `MTLDevice.maxBufferLength` in bytes.
    pub max_buffer_length_bytes: u64,
    /// Native hardware `bfloat` & `simdgroup_bfloat8x8` support (`Apple9+`).
    pub has_native_bf16: bool,
    /// Direct Metal 4.0 `<MetalPerformancePrimitives>` `matmul2d` Neural Accelerator support.
    pub has_metal4_mpp: bool,
    /// `libmlx` Neural Accelerator (`NAX`) kernel support (`M5/M6`).
    pub has_mlx_nax: bool,
    /// macOS 15+ detached `MTLResidencySet` 500ms heartbeat active.
    pub has_detached_residency: bool,
    /// Persistent on-disk `MTLBinaryArchive` pipeline cache active.
    pub binary_archive_active: bool,
    /// Selected multi-generation execution tier.
    pub exec_tier: GpuExecTier,
}

impl GpuCapabilities {
    /// Formats a compact one-line hardware summary suitable for startup logs.
    #[must_use]
    pub fn summary_line(&self) -> String {
        let (maj, min, pat) = self.macos_version;
        format!(
            "{} (Apple{}, {} GPU cores, macOS {maj}.{min}.{pat}, tier={}, nax={}, mpp={}, residency={}, archive={})",
            self.device_name,
            self.apple_gpu_family,
            self.gpu_core_count,
            self.exec_tier,
            self.has_mlx_nax,
            self.has_metal4_mpp,
            self.has_detached_residency,
            self.binary_archive_active
        )
    }
}

impl MlxBackend {
    /// Probes Apple Silicon Metal 3 / Metal 4 hardware capabilities (`M1` through `M6`).
    #[must_use]
    pub fn gpu_capabilities(&self) -> GpuCapabilities {
        let raw = raw_direct::probe_gpu_capabilities();
        let exec_tier = match raw.exec_tier {
            2 => GpuExecTier::Apple10Metal4Mpp,
            1 => GpuExecTier::Apple9NativeBf16,
            _ => GpuExecTier::Apple7_8Metal3,
        };
        GpuCapabilities {
            device_name: raw.device_name,
            apple_gpu_family: raw.apple_gpu_family,
            gpu_core_count: raw.gpu_core_count,
            macos_version: (raw.macos_major, raw.macos_minor, raw.macos_patch),
            physical_memory_bytes: raw.physical_memory_bytes,
            recommended_working_set_bytes: raw.recommended_working_set_bytes,
            max_buffer_length_bytes: raw.max_buffer_length_bytes,
            has_native_bf16: raw.has_native_bf16,
            has_metal4_mpp: raw.has_metal4_mpp,
            has_mlx_nax: raw.has_mlx_nax,
            has_detached_residency: raw.has_detached_residency,
            binary_archive_active: raw.binary_archive_active,
            exec_tier,
        }
    }

    /// Returns whether `libmlx` GPU Neural Accelerators (`NAX`, Apple M5/M6) are active.
    #[must_use]
    pub fn is_nax_available(&self) -> bool {
        raw_direct::mlx_is_nax_available()
    }

    /// Registers an evaluated weight tensor's backing `MTLBuffer` into OXIL's detached
    /// `MTLResidencySet` heartbeat (macOS 15+, never attached to any queue/CB).
    pub fn register_resident_weight(&self, tensor: &Tensor) {
        raw_direct::direct_residency_register(&tensor.inner);
    }

    /// Refreshes OXIL's detached `MTLResidencySet` keep-alive window on active inference.
    pub fn touch_residency(&self) {
        raw_direct::direct_residency_touch();
    }

    /// Releases all buffers tracked by OXIL's detached `MTLResidencySet`.
    pub fn clear_residency(&self) {
        raw_direct::direct_residency_clear();
    }

    /// Returns the number of unique backing `MTLBuffer`s currently tracked by the detached
    /// `MTLResidencySet` heartbeat.
    #[must_use]
    pub fn resident_weight_buffer_count(&self) -> u64 {
        raw_direct::direct_residency_buffer_count()
    }

    /// Verifies that Direct Metal device, command queue, persistent `MTLBinaryArchive`, and
    /// active hardware-tier pipelines compiled and initialized cleanly.
    #[must_use]
    pub fn direct_metal_selftest(&self) -> bool {
        raw_direct::direct_metal_selftest()
    }
}

/// Probed zero-copy Metal buffer metadata extracted from an evaluated MLX [`Tensor`].
#[derive(Debug, Clone, Copy)]
pub struct MetalBufInfo {
    /// Raw `MTLBuffer` handle + byte offset consumable by `oxil-metal`.
    pub raw: oxil_metal::RawBuf,
    /// Payload size in bytes.
    pub nbytes: u64,
    /// Tensor element dtype code (`0 = BF16`, `1 = F16`, `2 = F32`, `3 = U32`, `4 = U8`, `5 = I32`).
    pub dtype: u32,
    /// Whether the backing tensor is row-contiguous.
    pub is_contiguous: bool,
    /// Whether the underlying `mlx::core::array::Data` is uniquely owned (`CoW` safe for in-place write).
    pub is_donatable: bool,
}

impl MlxBackend {
    /// Inspects the backing `MTLBuffer` of an MLX [`Tensor`] (evaluating lazily if needed).
    /// Note: immutable model weights are pinned once by `ensure_plan_pinned`, while dynamic
    /// caches/transients are attached per-step via `transient_res` so MLX VRAM can be reclaimed.
    pub fn inspect_metal_buf(&self, tensor: &Tensor) -> Result<MetalBufInfo, BackendError> {
        let info = raw_direct::mlx_metal_inspect_buf(&tensor.inner)?;
        Ok(MetalBufInfo {
            raw: oxil_metal::RawBuf {
                mtl_buf: info.mtl_buf,
                offset: info.offset,
            },
            nbytes: info.nbytes,
            dtype: info.dtype,
            is_contiguous: info.is_contiguous,
            is_donatable: info.is_donatable,
        })
    }

    /// Ensures `tensor` is uniquely owned (`is_donatable()`), row-contiguous, and 16-byte aligned
    /// before in-place mutation by `oxil-metal`. Detaches via `mx::copy` if any snapshot
    /// (`HotSessionSnapshot` / `DFlashKvSnap`) shares the underlying buffer!
    pub fn ensure_mutable_metal_buf(
        &self,
        tensor: &mut Tensor,
    ) -> Result<MetalBufInfo, BackendError> {
        let info = raw_direct::mlx_metal_inspect_buf(&tensor.inner)?;
        if info.is_donatable && info.is_contiguous && (info.offset % 16) == 0 {
            return Ok(MetalBufInfo {
                raw: oxil_metal::RawBuf {
                    mtl_buf: info.mtl_buf,
                    offset: info.offset,
                },
                nbytes: info.nbytes,
                dtype: info.dtype,
                is_contiguous: info.is_contiguous,
                is_donatable: info.is_donatable,
            });
        }
        *tensor = Tensor::from_raw(raw_direct::mlx_metal_detach_copy(&tensor.inner)?);
        let detached = raw_direct::mlx_metal_inspect_buf(&tensor.inner)?;
        Ok(MetalBufInfo {
            raw: oxil_metal::RawBuf {
                mtl_buf: detached.mtl_buf,
                offset: detached.offset,
            },
            nbytes: detached.nbytes,
            dtype: detached.dtype,
            is_contiguous: detached.is_contiguous,
            is_donatable: detached.is_donatable,
        })
    }

    /// Allocates an uninitialized, uniquely-owned (`is_donatable = true`), 16-byte-aligned
    /// unified-memory MLX [`Tensor`] directly from MLX's Metal allocator with ZERO GPU launch.
    pub fn alloc_uninit_typed(
        &self,
        shape: &[i32],
        dtype_code: u32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_direct::mlx_metal_alloc_uninit(
            shape, dtype_code,
        )?))
    }

    /// Allocates an uninitialized `BF16` (`act_is_f16 = false`) or `F16` (`true`) tensor with ZERO GPU launch.
    pub fn alloc_uninit_act(
        &self,
        shape: &[i32],
        act_is_f16: bool,
    ) -> Result<Tensor, BackendError> {
        self.alloc_uninit_typed(shape, u32::from(act_is_f16))
    }

    /// Writes raw `BF16` or `F16` `u16` bits directly into a freshly allocated, evaluated MLX
    /// [`Tensor`] in unified memory with ZERO GPU launch or lazy graph creation.
    pub fn tensor_from_u16_act(
        &self,
        data: &[u16],
        shape: &[i32],
        is_f16: bool,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_direct::mlx_metal_write_u16_tensor(
            data, shape, is_f16,
        )?))
    }

    /// Batch CoW detach: inspects all `tensors` and detaches every shared, non-contiguous, or
    /// unaligned tensor in ONE `mx::synchronize` + ONE Metal blit command buffer (`< 0.8 ms`
    /// instead of `~25 ms` on Step 1 after `HotSessionSnapshot` restore!).
    pub fn ensure_mutable_metal_buf_batch(
        &self,
        tensors: &mut [&mut Tensor],
    ) -> Result<Vec<MetalBufInfo>, BackendError> {
        let mut infos = Vec::with_capacity(tensors.len());
        let mut to_detach: Vec<usize> = Vec::new();
        for (idx, t) in tensors.iter().enumerate() {
            let info = self.inspect_metal_buf(t)?;
            if !info.is_donatable || !info.is_contiguous || (info.raw.offset % 16) != 0 {
                to_detach.push(idx);
            }
            infos.push(info);
        }
        if to_detach.is_empty() {
            return Ok(infos);
        }
        // Release Metal 4 transient/batch residency sets BEFORE replacing or freeing shared
        // MLX Metal buffers during CoW detach (0 cost on steady-state steps when `to_detach` is empty).
        oxil_metal::clear_transient_residency();
        oxil_metal::qwen4_clear_batch_residency();
        let mut src_bufs = Vec::with_capacity(to_detach.len());
        let mut src_offs = Vec::with_capacity(to_detach.len());
        let mut dst_bufs = Vec::with_capacity(to_detach.len());
        let mut sizes = Vec::with_capacity(to_detach.len());
        let mut staged: Vec<(usize, Tensor, MetalBufInfo)> = Vec::with_capacity(to_detach.len());
        for idx in to_detach {
            if !infos[idx].is_contiguous {
                *tensors[idx] =
                    Tensor::from_raw(raw_direct::mlx_metal_detach_copy(&tensors[idx].inner)?);
                infos[idx] = self.inspect_metal_buf(tensors[idx])?;
                continue;
            }
            let src_info = infos[idx];
            let shape_i32: Vec<i32> = tensors[idx]
                .shape()
                .iter()
                .map(|&d| {
                    i32::try_from(d).map_err(|_| {
                        BackendError::InvalidShape(
                            "ensure_mutable_metal_buf_batch: dim overflows i32".into(),
                        )
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let dst = self.alloc_uninit_typed(&shape_i32, src_info.dtype)?;
            let dst_info = self.inspect_metal_buf(&dst)?;
            src_bufs.push(src_info.raw.mtl_buf);
            src_offs.push(src_info.raw.offset);
            dst_bufs.push(dst_info.raw.mtl_buf);
            sizes.push(src_info.nbytes);
            staged.push((idx, dst, dst_info));
        }
        if !staged.is_empty() {
            raw_direct::mlx_metal_copy_into_batch(&src_bufs, &src_offs, &dst_bufs, &sizes)?;
            for (idx, dst, dst_info) in staged {
                *tensors[idx] = dst;
                infos[idx] = dst_info;
            }
        }
        Ok(infos)
    }

    /// Synchronizes MLX's default GPU stream before handing off raw `MTLBuffer`s to `oxil-metal`.
    pub fn sync_for_metal(&self) {
        raw_direct::mlx_metal_sync_gpu();
        oxil_metal::commit_weight_residency();
    }

    /// Executes a zero-copy Direct Metal single-encoder affine `Q4`/`Q8` linear projection
    /// directly over MLX backing `MTLBuffer`s using the active Apple Silicon tier shader
    /// (`Apple7/8` Metal 3 contiguous QMV or `Apple9+` INT-pipe `0x43004300u` native `bfloat`).
    pub fn direct_affine_linear(
        &self,
        x: &Tensor,
        w: &Tensor,
        scales: &Tensor,
        biases: &Tensor,
        group_size: i32,
        bits: i32,
    ) -> Result<Tensor, BackendError> {
        Ok(Tensor::from_raw(raw_direct::op_direct_affine_linear(
            &x.inner,
            &w.inner,
            &scales.inner,
            &biases.inner,
            group_size,
            bits,
        )?))
    }
}

#[cfg(test)]
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::map_unwrap_or
)]
mod tests {
    use crate::types::TensorShape;
    use crate::{ComputeBackend, QuantArgs, require_metal_backend};

    #[test]
    fn gate_m1_zero_copy_mlx_oxil_metal_parity_and_cow() -> Result<(), Box<dyn std::error::Error>> {
        let backend = require_metal_backend!();
        let m = 8usize;
        let n = 128usize;
        let k = 512usize;

        let mut rng: u64 = 0xCAFE_BABE_1234_5678;
        let mut next_f = || -> f32 {
            rng = rng
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (((rng >> 40) & 0xFF_FFFF) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        };
        let x_data: Vec<f32> = (0..m * k)
            .map(|i| {
                if i % k == 7 {
                    next_f() * 500.0
                } else {
                    next_f() * 1.5
                }
            })
            .collect();
        let w_data: Vec<f32> = (0..n * k).map(|_| next_f() * 0.2).collect();

        let bf16_ref = backend.zeros_bf16(&[1])?;
        let x_f32 = backend.tensor_from_f32(&x_data, &TensorShape::new(vec![m, k]))?;
        let x_bf16 = backend.cast_like(&x_f32, &bf16_ref)?;
        let w_f32 = backend.tensor_from_f32(&w_data, &TensorShape::new(vec![n, k]))?;
        let w_bf16 = backend.cast_like(&w_f32, &bf16_ref)?;

        for &bits in &[4i32, 8i32] {
            let qa = QuantArgs {
                group_size: 64,
                bits,
                mode: "affine",
            };
            let q = backend.quantize_affine(&w_bf16, 64, bits)?;
            let y_mlx =
                backend.quantized_matmul(&x_bf16, &q.weight, &q.scales, Some(&q.biases), qa)?;
            let mut y_direct = backend.zeros_bf16(&[m as i32, n as i32])?;
            backend.eval(&x_bf16)?;
            backend.eval(&q.weight)?;
            backend.eval(&q.scales)?;
            backend.eval(&q.biases)?;
            backend.eval(&y_mlx)?;
            backend.eval(&y_direct)?;

            // Clone `y_direct` to simulate a `HotSessionSnapshot` sharing the buffer!
            let snap = y_direct.clone();
            let before_info = backend.inspect_metal_buf(&y_direct)?;
            assert!(
                !before_info.is_donatable,
                "cloned tensor must NOT be donatable before CoW detach"
            );

            // `ensure_mutable_metal_buf` MUST detach `y_direct` so `snap` stays zeroed!
            let y_info = backend.ensure_mutable_metal_buf(&mut y_direct)?;
            assert!(
                y_info.is_donatable,
                "detached tensor must be uniquely owned"
            );
            assert_ne!(
                y_info.raw.mtl_buf, before_info.raw.mtl_buf,
                "CoW detach must allocate a distinct backing MTLBuffer"
            );

            let bx = backend.inspect_metal_buf(&x_bf16)?;
            let bw = backend.inspect_metal_buf(&q.weight)?;
            let bs = backend.inspect_metal_buf(&q.scales)?;
            let bb = backend.inspect_metal_buf(&q.biases)?;
            backend.sync_for_metal();

            oxil_metal::qgemm_raw(
                bx.raw,
                bw.raw,
                bs.raw,
                bb.raw,
                y_info.raw,
                m as u32,
                n as u32,
                k as u32,
                bits as u32,
                64,
                0,
                0,
                true,
            )
            .map_err(|e| format!("{e}"))?;

            // 1. Snapshot immutability check: `snap` must still be 100% zeros!
            let snap_vals = snap.to_vec_f32()?;
            assert!(
                snap_vals.iter().all(|&v| v == 0.0),
                "CoW violation: HotSessionSnapshot buffer was mutated!"
            );

            // 2. Numerical parity vs libmlx::quantized_matmul!
            let ref_vals = y_mlx.to_vec_f32()?;
            let got_vals = y_direct.to_vec_f32()?;
            let (mut d2, mut r2) = (0.0f64, 0.0f64);
            for (&g, &r) in got_vals.iter().zip(ref_vals.iter()) {
                d2 += f64::from(g - r).powi(2);
                r2 += f64::from(r).powi(2);
            }
            let rel_l2 = d2.sqrt() / (r2.sqrt() + 1e-12);
            eprintln!(
                "  GATE M1 zero-copy MLX<->oxil-metal Q{bits}: rel_l2={rel_l2:.3e} (CoW PASS)"
            );
            assert!(
                rel_l2 < 5e-3,
                "MLX <-> oxil-metal zero-copy Q{bits} parity failed: rel_l2={rel_l2:.3e}"
            );

            // 3. Fused lm_head_argmax zero-copy exact parity vs MLX!
            let arg_ids = oxil_metal::lm_head_argmax_raw(
                bx.raw,
                bw.raw,
                bs.raw,
                bb.raw,
                m as u32,
                n as u32,
                k as u32,
                bits as u32,
                64,
                true,
            )
            .map_err(|e| format!("{e}"))?;
            for row in 0..m {
                let slice = &ref_vals[row * n..(row + 1) * n];
                let ref_arg = slice
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.total_cmp(b))
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0);
                assert_eq!(
                    arg_ids[row], ref_arg,
                    "zero-copy lm_head_argmax Q{bits} row {row} mismatch"
                );
            }
        }
        Ok(())
    }
}
