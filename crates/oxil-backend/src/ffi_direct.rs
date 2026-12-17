//! `cxx` FFI bridge for direct Apple Metal 3 / Metal 4 multi-generation capabilities,
//! detached `MTLResidencySet` heartbeat, `MTLBinaryArchive` cache, and zero-copy dispatch.

#[allow(
    unsafe_code,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::clone_on_copy
)]
#[cxx::bridge(namespace = "oxil::bridge")]
pub(crate) mod raw_direct {
    /// Raw hardware capability probe returned by Apple Metal & IORegistry (`M1` through `M6`).
    #[derive(Debug, Clone)]
    pub struct GpuCapabilitiesRaw {
        pub device_name: String,
        pub apple_gpu_family: u32,
        pub gpu_core_count: u32,
        pub macos_major: u32,
        pub macos_minor: u32,
        pub macos_patch: u32,
        pub physical_memory_bytes: u64,
        pub recommended_working_set_bytes: u64,
        pub max_buffer_length_bytes: u64,
        pub has_native_bf16: bool,
        pub has_metal4_mpp: bool,
        pub has_mlx_nax: bool,
        pub has_detached_residency: bool,
        pub binary_archive_active: bool,
        pub exec_tier: u32,
    }

    /// Zero-copy backing `MTLBuffer` descriptor inspected from an evaluated `mlx::core::array`.
    #[derive(Debug, Clone, Copy)]
    pub struct MlxMetalBufInfoRaw {
        pub mtl_buf: u64,
        pub offset: u64,
        pub nbytes: u64,
        /// `0 = BF16`, `1 = F16`, `2 = F32`, `3 = U32`, `4 = U8`, `5 = I32`, `99 = other`.
        pub dtype: u32,
        pub is_contiguous: bool,
        pub is_donatable: bool,
    }

    unsafe extern "C++" {
        include!("bridge.hpp");
        include!("metal_direct.hpp");

        type MlxArray = crate::ffi::raw::MlxArray;

        fn probe_gpu_capabilities() -> GpuCapabilitiesRaw;
        fn mlx_is_nax_available() -> bool;
        fn direct_residency_register(arr: &MlxArray);
        fn direct_residency_touch();
        fn direct_residency_clear();
        fn direct_residency_buffer_count() -> u64;
        fn direct_metal_selftest() -> bool;
        fn mlx_metal_inspect_buf(arr: &MlxArray) -> Result<MlxMetalBufInfoRaw>;
        fn mlx_metal_detach_copy(arr: &MlxArray) -> Result<UniquePtr<MlxArray>>;
        fn mlx_metal_alloc_uninit(shape: &[i32], dtype_code: u32) -> Result<UniquePtr<MlxArray>>;
        fn mlx_metal_write_u16_tensor(
            data: &[u16],
            shape: &[i32],
            is_f16: bool,
        ) -> Result<UniquePtr<MlxArray>>;
        fn mlx_metal_copy_into_batch(
            src_bufs: &[u64],
            src_offs: &[u64],
            dst_bufs: &[u64],
            sizes: &[u64],
        ) -> Result<()>;
        fn mlx_metal_sync_gpu();
        fn op_direct_affine_linear(
            x: &MlxArray,
            w: &MlxArray,
            scales: &MlxArray,
            biases: &MlxArray,
            group_size: i32,
            bits: i32,
        ) -> Result<UniquePtr<MlxArray>>;
    }
}
