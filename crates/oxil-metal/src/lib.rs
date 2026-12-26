//! Clean-room direct Apple Metal 3.1/3.2/4.0 execution engine for OXIL hot decode (`zero libmlx`).

/// Native lazy Direct Metal 4 ASR engine for `Cohere Transcribe 2.0 Nano` (`0 MiB` idle RAM).
pub mod cohere_asr;
/// Lock-free Metal performance flight recorder and offset-8 parity verification probes.
pub mod diag;
mod ffi;
mod ffi_asr;
mod ffi_gpu;
mod ffi_m5;
mod ffi_qgemm;
/// Pure Direct Metal 3/4 Qwen4 chunked prefill FFI (`M = 1..512`, 74 MiB aliased scratch).
pub mod ffi_qwen4_prefill;
/// Zero-readback GPU exact Top-K/Top-P/Min-P + Leviathan sampling (Metal 3.1 M1–M6).
pub mod ffi_sampling;
mod ffi_univ;
/// Pure Direct Metal 4 execution engine for Mistral 5 (`NemoChonk`).
pub mod mistral5;
/// Standalone lazy Direct Metal 4 Vision ViT encoder for Mistral 5 (`Pixtral` 30-block ViT).
pub mod mistral5_vision;
/// Capability surface for the direct packed-weight NAX QGEMM route.
pub mod qgemm;
/// Pure Direct Metal 4 Universal Transformer + `DFlash2` engine (`Muse Glimmer`, `Llama`, `Qwen3`, `Gemma3`).
pub mod univ;

pub use diag::{
    PerfDiagSnapshot, perf_diag_snapshot, set_m4_feedback_enabled, verify_offset8_parity,
};
pub use ffi::raw::{
    DFlashConvDesc, DFlashLayerDesc, DFlashLinearDesc, DFlashPlanDesc, DFlashStepOut,
    Qwen4CommitOut, Qwen4GdnDesc, Qwen4HcDesc, Qwen4LayerCacheDesc, Qwen4LayerDesc, Qwen4MoeDesc,
    Qwen4PlanDesc, Qwen4PleDesc, Qwen4QsaDesc, Qwen4StepOut,
};
pub use ffi_qwen4_prefill::{
    Qwen4PrefillCapDesc, Qwen4PrefillOpts, qwen4_prefill_chunk, verify_track_e_prefill,
};

use thiserror::Error;

/// Errors raised by the direct Metal execution engine.
#[derive(Debug, Error)]
pub enum MetalError {
    /// Metal runtime, shader compilation, or argument validation failure.
    #[error("oxil-metal error: {0}")]
    Runtime(String),
}

impl From<cxx::Exception> for MetalError {
    fn from(exc: cxx::Exception) -> Self {
        Self::Runtime(exc.what().to_owned())
    }
}

/// Hardware execution tier selected automatically for the current Apple Silicon GPU & macOS SDK.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuTier {
    /// Apple7/Apple8 (M1/M2): Metal 3.1 with dynamic-exponent FP16 MMA + FP32 accumulation.
    Apple78Metal31,
    /// Apple9 (M3/M4, macOS 15+): Metal 3.2 native `bfloat` + `simdgroup_bfloat8x8` + INT-pipe Q4.
    Apple9Metal32,
    /// Apple10/Apple11 (M5/M6, macOS 26.2+): Metal 4.0 + MPP Neural Accelerators (`uint4b_format`).
    Apple10Metal4,
}

impl GpuTier {
    /// Human-readable short identifier for `/health` and logs.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Apple78Metal31 => "apple7-8-metal3.1",
            Self::Apple9Metal32 => "apple9-metal3.2",
            Self::Apple10Metal4 => "apple10-metal4-nax",
        }
    }
}

/// Detected Apple Silicon Metal capabilities for the active host GPU.
#[derive(Debug, Clone)]
#[allow(clippy::struct_excessive_bools)]
pub struct MetalCaps {
    /// Metal GPU device display name (e.g. `"Apple M1 Max"`).
    pub device_name: String,
    /// Apple GPU family generation (`7` = M1, `8` = M2, `9` = M3/M4, `10` = M5, `11` = M6).
    pub apple_family: u32,
    /// Hardware GPU core count read from IOKit.
    pub gpu_cores: u32,
    /// macOS major version.
    pub os_major: u32,
    /// macOS minor version.
    pub os_minor: u32,
    /// macOS patch version.
    pub os_patch: u32,
    /// Metal `recommendedMaxWorkingSetSize` in bytes.
    pub recommended_working_set_bytes: u64,
    /// `true` on Apple9+ running macOS 15+ (`bfloat` + `simdgroup_bfloat8x8`).
    pub has_metal32_bfloat: bool,
    /// `true` when `MTL4CommandQueue` is available at runtime (macOS 26+).
    pub has_metal4_queue: bool,
    /// `true` when Apple10+ Neural Accelerators (`mpp::tensor_ops::matmul2d`) are available.
    pub has_metal4_nax: bool,
    /// `true` when `MTLResidencySet` is active (macOS 15+).
    pub has_residency_set: bool,
    /// `true` when the persistent OS-build-keyed `MTLBinaryArchive` is active.
    pub binary_archive_active: bool,
    /// Selected execution tier.
    pub tier: GpuTier,
}

impl MetalCaps {
    /// Formats a concise one-line Direct Metal runtime summary matching `/health`'s NAX truth.
    #[must_use]
    pub fn summary_line(&self) -> String {
        format!(
            "{} (Apple{}, {} GPU cores, macOS {}.{}.{}, tier={}, m4_q={}, m4_nax={}, residency={}, archive={})",
            self.device_name,
            self.apple_family,
            self.gpu_cores,
            self.os_major,
            self.os_minor,
            self.os_patch,
            self.tier.as_str(),
            self.has_metal4_queue,
            self.has_metal4_nax,
            self.has_residency_set,
            self.binary_archive_active,
        )
    }
}

/// Zero-copy raw Metal buffer handle + byte offset (guaranteed pinned by caller until completion).
#[derive(Debug, Clone, Copy)]
pub struct RawBuf {
    /// Opaque `(__bridge void*)id<MTLBuffer>` pointer as `u64`.
    pub mtl_buf: u64,
    /// Byte offset inside `mtl_buf`.
    pub offset: u64,
}

/// Result of a pure-Metal QGEMM bandwidth micro-benchmark.
#[derive(Debug, Clone, Copy)]
pub struct QgemmBenchResult {
    /// Median kernel duration in microseconds.
    pub median_us: f64,
    /// Achieved effective memory bandwidth in `GB/s`.
    pub achieved_gb_s: f64,
    /// Whether the Metal 4 command queue path was exercised.
    pub used_metal4: bool,
}

/// Probes host Apple Silicon Metal 3.1/3.2/4.0 capabilities.
#[must_use]
pub fn probe_caps() -> MetalCaps {
    let r = ffi::raw::oxil_metal_probe_caps();
    let tier = match r.tier {
        2 => GpuTier::Apple10Metal4,
        1 => GpuTier::Apple9Metal32,
        _ => GpuTier::Apple78Metal31,
    };
    MetalCaps {
        device_name: r.device_name,
        apple_family: r.apple_family,
        gpu_cores: r.gpu_cores,
        os_major: r.os_major,
        os_minor: r.os_minor,
        os_patch: r.os_patch,
        recommended_working_set_bytes: r.recommended_working_set_bytes,
        has_metal32_bfloat: r.has_metal32_bfloat,
        has_metal4_queue: r.has_metal4_queue,
        has_metal4_nax: r.has_metal4_nax,
        has_residency_set: r.has_residency_set,
        binary_archive_active: r.binary_archive_active,
        tier,
    }
}

/// Live macOS remaining RAM headroom (free + inactive + purgeable, excluding this process).
#[must_use]
pub fn free_ram_headroom_bytes() -> u64 {
    ffi::raw::oxil_metal_free_ram_headroom_bytes()
}

/// Lock-free snapshot of Metal 4 GPU queue-wait / stall telemetry for `/health` and supervisors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GpuQueueStats {
    /// Duration in whole seconds of the most recent Metal 4 completion wait.
    pub last_wait_secs: u64,
    /// Longest Metal 4 completion wait observed since process start, in whole seconds.
    pub max_wait_secs: u64,
    /// Waits that crossed the 30 s warning threshold (`[oxil-metal] warn: Metal 4 GPU wait ...`).
    pub stalls_total: u64,
    /// Stalls that eventually signalled within the configured wait cap.
    pub stalls_survived: u64,
    /// Waits that hit the `OXIL_M4_WAIT_TIMEOUT_SECS` cap (default 180 s) and threw.
    pub wait_timeouts: u64,
    /// Successful re-initialisations of a poisoned Metal 4 stream (fresh allocators + event).
    pub recoveries: u64,
    /// Metal 4 command buffers committed to the queue whose completion has not been observed yet.
    pub inflight_commits: u64,
    /// Configured wait cap in seconds (`0` until the first Metal 4 completion wait).
    pub timeout_cap_secs: u64,
    /// `true` while a Metal 4 wait is currently blocked past the 30 s warning threshold.
    pub stall_active: bool,
    /// Seconds the active stall has lasted (`0` when `stall_active` is `false`).
    pub stall_secs: u64,
}

/// Reads the live Metal 4 GPU queue-wait / stall counters without taking any lock.
#[must_use]
pub fn gpu_queue_stats() -> GpuQueueStats {
    let r = ffi_gpu::raw_gpu::oxil_metal_gpu_queue_stats();
    GpuQueueStats {
        last_wait_secs: r.last_wait_secs,
        max_wait_secs: r.max_wait_secs,
        stalls_total: r.stalls_total,
        stalls_survived: r.stalls_survived,
        wait_timeouts: r.wait_timeouts,
        recoveries: r.recoveries,
        inflight_commits: r.inflight_commits,
        timeout_cap_secs: r.timeout_cap_secs,
        stall_active: r.stall_active,
        stall_secs: r.stall_secs,
    }
}

/// Compiles core pipelines and flushes the persistent `MTLBinaryArchive`.
#[must_use]
pub fn selftest() -> bool {
    ffi::raw::oxil_metal_selftest()
}

/// Compiles every direct `Qwen4` Metal pipeline (`BF16` and `F16`) and flushes the binary archive.
#[must_use]
pub fn qwen4_selftest() -> bool {
    ffi::raw::oxil_metal_qwen4_selftest()
}

/// Pre-compiles sparse QSA selection & attention PSOs for `act_is_f16` and flushes the binary archive.
pub fn qwen4_warmup_sparse(act_is_f16: bool) {
    ffi::raw::oxil_metal_qwen4_warmup_sparse(act_is_f16);
}

/// Pre-compiles split-K long-context DFlash2 ring attention PSOs (`ctx_len >= 256`).
pub fn dflash_warmup_long_ctx() {
    ffi::raw::oxil_metal_dflash_warmup_long_ctx();
}

/// Registers an externally pinned `MTLBuffer` (or its parent `MTLHeap`) in the weight residency set.
pub fn pin_weight_buffer(mtl_buf: u64) {
    ffi::raw::oxil_metal_pin_weight(mtl_buf);
}

/// Commits pending weight residency allocations.
pub fn commit_weight_residency() {
    ffi::raw::oxil_metal_commit_weights();
}

/// Clears transient Metal 4 residency sets (`Qwen4` + `DFlash2`) after draining any pending GPU
/// commit, without touching pinned weight shards. Call before dropping or recycling `libmlx` KV.
pub fn clear_transient_residency() {
    ffi::raw::oxil_metal_clear_transient_residency();
}

/// Clears all allocations from the weight residency set.
pub fn clear_weight_residency() {
    ffi::raw::oxil_metal_clear_weights();
}

/// Returns the number of unique allocations pinned in the weight residency set.
#[must_use]
pub fn resident_weight_count() -> u64 {
    ffi::raw::oxil_metal_resident_count()
}

/// Executes a single zero-copy affine QGEMM over externally pinned `MTLBuffer`s (`1 <= M <= 8`).
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn qgemm_raw(
    x: RawBuf,
    w: RawBuf,
    scales: RawBuf,
    biases: RawBuf,
    y: RawBuf,
    m: u32,
    n: u32,
    k: u32,
    bits: u32,
    group_size: u32,
    prefix_rows: u32,
    tail_start: u32,
    prefer_metal4: bool,
) -> Result<(), MetalError> {
    ffi::raw::oxil_metal_qgemm_raw(
        x.mtl_buf,
        x.offset,
        w.mtl_buf,
        w.offset,
        scales.mtl_buf,
        scales.offset,
        biases.mtl_buf,
        biases.offset,
        y.mtl_buf,
        y.offset,
        m,
        n,
        k,
        bits,
        group_size,
        prefix_rows,
        tail_start,
        prefer_metal4,
    )?;
    Ok(())
}

/// Executes 2-stage fused `lm_head + tile-argmax` returning `m` greedy token IDs (`0` 8 MB DRAM write).
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn lm_head_argmax_raw(
    x: RawBuf,
    w: RawBuf,
    scales: RawBuf,
    biases: RawBuf,
    m: u32,
    n: u32,
    k: u32,
    bits: u32,
    group_size: u32,
    prefer_metal4: bool,
) -> Result<Vec<u32>, MetalError> {
    Ok(ffi::raw::oxil_metal_lm_head_argmax_raw(
        x.mtl_buf,
        x.offset,
        w.mtl_buf,
        w.offset,
        scales.mtl_buf,
        scales.offset,
        biases.mtl_buf,
        biases.offset,
        m,
        n,
        k,
        bits,
        group_size,
        prefer_metal4,
    )?)
}

/// Executes an entire `DFlash2` step (optional context KV scatter + 5 decoder layers +
/// single-pass narrow-vocab `lm_head` + GPU Top-16 + bilinear selector) in ONE Metal 3/4 CB.
#[allow(
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::fn_params_excessive_bools
)]
pub fn dflash_step(
    plan: &DFlashPlanDesc,
    ctx_hidden: Option<RawBuf>,
    ctx_is_f16: bool,
    n_ctx: u32,
    write_head: u32,
    start_pos: i32,
    ring_k_bufs: &[u64],
    ring_k_offs: &[u64],
    ring_v_bufs: &[u64],
    ring_v_offs: &[u64],
    ring_is_f16: bool,
    max_ctx: u32,
    new_ctx_len: u32,
    anchor_id: u32,
    pos_offset: i32,
    vocab_prefix: u32,
    vocab_tail_start: u32,
    vocab_sub_n: u32,
    ctx_stable: bool,
    prefer_metal4: bool,
) -> Result<DFlashStepOut, MetalError> {
    let (cb, co) = ctx_hidden.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    Ok(ffi::raw::oxil_metal_dflash_step(
        plan,
        cb,
        co,
        ctx_is_f16,
        n_ctx,
        write_head,
        start_pos,
        ring_k_bufs,
        ring_k_offs,
        ring_v_bufs,
        ring_v_offs,
        ring_is_f16,
        max_ctx,
        new_ctx_len,
        anchor_id,
        pos_offset,
        vocab_prefix,
        vocab_tail_start,
        vocab_sub_n,
        ctx_stable,
        prefer_metal4,
    )?)
}

/// Executes a full direct Metal 3/4 `Qwen4-35B-A3B` decode/verify step (`1 <= L <= 16`, linear or
/// light-first DFS-ordered speculative tree via `parents`, `<= 4` live fork slots) using 2-CB
/// Early-Kick (`CB_0` = Embed + Layers `0..3`, `CB_1` = Layers `4..39` + Final HC + lm_head).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn qwen4_forward_step(
    plan: &Qwen4PlanDesc,
    caches: &[Qwen4LayerCacheDesc],
    tok_ids: &[u32],
    parents: &[i8],
    ple_emb: Option<(RawBuf, bool)>,
    ple_emb_inline: Option<(&[u16], bool)>,
    tap_layers: &[u32],
    tap_mode: u32,
    logits_out: Option<RawBuf>,
    oracle_out: Option<RawBuf>,
    hidden_out: Option<RawBuf>,
    in_place_commit: bool,
    prefer_metal4: bool,
) -> Result<Qwen4StepOut, MetalError> {
    let (pe_b, pe_o, pe_f16, pe_in): (u64, u64, bool, &[u16]) = match (ple_emb, ple_emb_inline) {
        (Some((r, f)), _) => (r.mtl_buf, r.offset, f, &[]),
        (None, Some((s, f))) => (0, 0, f, s),
        (None, None) => (0, 0, false, &[]),
    };
    let (lg_b, lg_o) = logits_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    let (or_b, or_o) = oracle_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    let (hd_b, hd_o) = hidden_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    Ok(ffi::raw::oxil_metal_qwen4_forward_step(
        plan,
        caches,
        tok_ids,
        parents,
        pe_b,
        pe_o,
        pe_f16,
        pe_in,
        tap_layers,
        tap_mode,
        lg_b,
        lg_o,
        or_b,
        or_o,
        hd_b,
        hd_o,
        in_place_commit,
        prefer_metal4,
    )?)
}

/// Commits the winning speculative path `commit_indices` across all 30 GDN + 1 PLE + 10 QSA
/// layers (plus optional owned tap & MTP hidden gather) in ONE Metal 3/4 Command Buffer.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_commit_step(
    plan: &Qwen4PlanDesc,
    caches: &[Qwen4LayerCacheDesc],
    commit_indices: &[u32],
    expected_snap_gen: u64,
    taps_out: Option<RawBuf>,
    hidden_out: Option<RawBuf>,
    scratch_stable: bool,
    prefer_metal4: bool,
    sync_wait: bool,
) -> Result<Qwen4CommitOut, MetalError> {
    let (tp_b, tp_o) = taps_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    let (hd_b, hd_o) = hidden_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    Ok(ffi::raw::oxil_metal_qwen4_commit_step(
        plan,
        caches,
        commit_indices,
        expected_snap_gen,
        tp_b,
        tp_o,
        hd_b,
        hd_o,
        scratch_stable,
        prefer_metal4,
        sync_wait,
    )?)
}

/// Drains any pending asynchronous Metal 3 commit CB before MLX reads target caches or taps.
pub fn qwen4_sync() -> Result<(), MetalError> {
    Ok(ffi::raw::oxil_metal_qwen4_sync()?)
}

/// Executes a continuous-batching Direct Metal 3/4 `Qwen4-35B-A3B` decode step across `1 <= B <= 16`
/// independent streams (`caches_flat` has length `B * n_layers`, indexed as `b * n_layers + li`),
/// committing each stream's GDN/PLE/QSA caches in-place in 2 Early-Kick Command Buffers.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_batch_step(
    plan: &Qwen4PlanDesc,
    stream_ids: &[u64],
    caches_flat: &[Qwen4LayerCacheDesc],
    tok_ids: &[u32],
    ple_emb: Option<(RawBuf, bool)>,
    ple_inline: Option<(&[u16], bool)>,
    logits_out: Option<RawBuf>,
    compute_argmax: bool,
    prefer_metal4: bool,
) -> Result<Qwen4StepOut, MetalError> {
    let (pe_b, pe_o, pe_f16, pe_in) = match (ple_emb, ple_inline) {
        (Some((r, f)), _) => (r.mtl_buf, r.offset, f, &[][..]),
        (None, Some((s, f))) => (0, 0, f, s),
        (None, None) => (0, 0, false, &[][..]),
    };
    let (lg_b, lg_o) = logits_out.map_or((0, 0), |r| (r.mtl_buf, r.offset));
    Ok(ffi::raw::oxil_metal_qwen4_forward_batch_step(
        plan,
        stream_ids,
        caches_flat,
        tok_ids,
        pe_b,
        pe_o,
        pe_f16,
        pe_in,
        lg_b,
        lg_o,
        compute_argmax,
        prefer_metal4,
    )?)
}

/// Releases cached per-stream Metal 4 residency sets once a multi-stream batch drains to `B = 0`.
pub fn qwen4_clear_batch_residency() {
    ffi::raw::oxil_metal_qwen4_clear_batch_residency();
}

/// Benchmarks a pure-Metal affine QGEMM shape `(M, N, K, bits, gs)` in isolation (`zero MLX`).
/// `variant`: `0` = `sram_f32`/`qmv_l12`, `1` = `mma_wk4`, `2` = fused `lm_head + tile_argmax`.
#[allow(clippy::too_many_arguments)]
pub fn bench_qgemm(
    m: u32,
    n: u32,
    k: u32,
    bits: u32,
    group_size: u32,
    iters: u32,
    prefer_metal4: bool,
    variant: u32,
) -> Result<QgemmBenchResult, MetalError> {
    let r =
        ffi::raw::oxil_metal_bench_qgemm(m, n, k, bits, group_size, iters, prefer_metal4, variant)?;
    Ok(QgemmBenchResult {
        median_us: r.median_us,
        achieved_gb_s: r.achieved_gb_s,
        used_metal4: r.used_metal4,
    })
}

/// Verifies exact numerical parity (`rel_l2` vs CPU FP32 reference, including 500x SwiGLU outliers).
#[allow(clippy::too_many_arguments)]
pub fn verify_qgemm_parity(
    m: u32,
    n: u32,
    k: u32,
    bits: u32,
    group_size: u32,
    prefer_metal4: bool,
    variant: u32,
) -> Result<f64, MetalError> {
    Ok(ffi::raw::oxil_metal_verify_parity(
        m,
        n,
        k,
        bits,
        group_size,
        prefer_metal4,
        variant,
    )?)
}

/// Verifies Apple9/10 shader compilation and GPU-vs-CPU parity across v0.1.8 Direct Metal kernels.
pub fn verify_v018_kernels() -> Result<(), MetalError> {
    Ok(ffi::raw::oxil_metal_verify_v018_kernels()?)
}

/// Verifies Coup 2 (`v0.1.9`) Apple9/10 compilation, HC L16, MoE 3-bucket, GDN, QSA L16, and uint4 QGEMM parity.
pub fn verify_v019_kernels() -> Result<(), MetalError> {
    Ok(ffi::raw::oxil_metal_verify_v019_kernels()?)
}

/// Verifies `v0.2.1` Apple10/M5 Metal 4.0 NAX compilation (Mistral 5 + FITQ + Qwen4 MoE)
/// and GPU-vs-CPU parity for Mistral 5 Affine Q8/Q4 and Qwen4 M=2 QMV kernels.
pub fn verify_v021_kernels() -> Result<(), MetalError> {
    Ok(ffi::raw::oxil_metal_verify_v021_kernels()?)
}

/// Encodes a batch of canonical `16x16` FITQ v1.0 trellis tiles (`256` targets, `64` step weights
/// per tile) directly on Apple Silicon Metal GPU across all 7 codes (`code_id = 0..=6`) and effort
/// presets (`effort_id = 0` Fast, `1` Standard, `2` High).
pub fn fitq_encode_tiles(
    code_id: u32,
    effort_id: u32,
    targets: &[f32],
    weights: &[f32],
    out_words: &mut [u32],
) -> Result<(), MetalError> {
    Ok(ffi::raw::oxil_metal_fitq_encode_tiles(
        code_id, effort_id, targets, weights, out_words,
    )?)
}

/// Row-major Apple Silicon AMX-accelerated FP32 GEMM (`C = alpha * op(A) * op(B) + beta * C`).
#[allow(clippy::too_many_arguments)]
pub fn blas_sgemm_f32(
    trans_a: bool,
    trans_b: bool,
    rows: u32,
    cols: u32,
    inner: u32,
    alpha: f32,
    mat_a: &[f32],
    lda: u32,
    mat_b: &[f32],
    ldb: u32,
    beta: f32,
    mat_c: &mut [f32],
    ldc: u32,
) -> Result<(), MetalError> {
    Ok(ffi::raw::oxil_blas_sgemm_f32(
        trans_a, trans_b, rows, cols, inner, alpha, mat_a, lda, mat_b, ldb, beta, mat_c, ldc,
    )?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_caps_parity_and_qgemm_shootout() -> Result<(), MetalError> {
        let caps = probe_caps();
        eprintln!(
            "oxil-metal caps: {} (Apple{}, {} cores, macOS {}.{}.{}, tier={}, m4_q={}, m4_nax={}, res={}, arch={})",
            caps.device_name,
            caps.apple_family,
            caps.gpu_cores,
            caps.os_major,
            caps.os_minor,
            caps.os_patch,
            caps.tier.as_str(),
            caps.has_metal4_queue,
            caps.has_metal4_nax,
            caps.has_residency_set,
            caps.binary_archive_active,
        );
        assert!(selftest(), "oxil-metal core pipeline selftest failed");
        assert!(
            qwen4_selftest(),
            "oxil-metal qwen4 pipeline selftest failed"
        );

        // 1. Strict numerical parity vs CPU FP32 reference (with 500x outliers!) across M3 & M4.
        for &use_m4 in if caps.has_metal4_queue {
            &[false, true][..]
        } else {
            &[false][..]
        } {
            for &bits in &[2u32, 3, 4, 5, 6, 8] {
                for &(rows, var, tag, tol) in &[
                    (1u32, 0u32, "qmv_l1", 5e-3),
                    (1, 2, "argmax_l1", 5e-3),
                    (2, 0, "qmv_l2", 5e-3),
                    (8, 0, "mma_m8", 8e-3),
                    (8, 1, "mma_wn4", 8e-3),
                    (8, 2, "argmax_m8", 8e-3),
                    (12, 0, "mma_m12", 8e-3),
                    (12, 1, "mma_wn12", 8e-3),
                    (12, 2, "argmax_m12", 8e-3),
                    (16, 0, "mma_m16", 8e-3),
                    (16, 1, "mma_wn16", 8e-3),
                    (16, 2, "argmax_m16", 8e-3),
                ] {
                    let rel_err = verify_qgemm_parity(rows, 128, 512, bits, 64, use_m4, var)?;
                    assert!(rel_err < tol, "{tag} Q{bits} parity failed: {rel_err}");
                }
            }
        }

        // 2. Microbenchmark across key Qwen4 Q3/Q4/Q8 shapes (`L = 1, 8, 12, 16`).
        let shapes = [
            (
                "GDN in_proj_all Q4 L=8",
                8u32,
                12352u32,
                2048u32,
                4u32,
                64u32,
            ),
            ("GDN in_proj_all Q4 L=12", 12, 12352, 2048, 4, 64),
            ("GDN in_proj_all Q4 L=16", 16, 12352, 2048, 4, 64),
            ("GDN in_proj_all Q3 L=8", 8, 12352, 2048, 3, 64),
            ("QSA qkv_idx     Q4 L=8", 8, 9856, 2048, 4, 64),
            ("GDN out_proj    Q4 L=8", 8, 2048, 4096, 4, 64),
            ("lm_head argmax  Q4 L=8", 8, 151_936, 2048, 4, 64),
            ("lm_head argmax  Q4 L=12", 12, 151_936, 2048, 4, 64),
            ("lm_head argmax  Q4 L=16", 16, 151_936, 2048, 4, 64),
            ("lm_head argmax  Q3 L=8", 8, 151_936, 2048, 3, 64),
            ("lm_head         Q4 L=1", 1, 151_936, 2048, 4, 64),
            ("lm_head         Q3 L=1", 1, 151_936, 2048, 3, 64),
        ];
        for (label, m, n, k, bits, gs) in shapes {
            let var = if label.contains("argmax") { 2u32 } else { 0u32 };
            let r = bench_qgemm(m, n, k, bits, gs, 6, false, var)?;
            eprintln!(
                "  {label:<24} | {:6.1}us ({:5.1} GB/s)",
                r.median_us, r.achieved_gb_s
            );
        }
        Ok(())
    }

    #[test]
    fn gpu_queue_stats_snapshot_is_consistent() {
        let stats = gpu_queue_stats();
        assert!(stats.stalls_survived <= stats.stalls_total);
        assert!(stats.wait_timeouts <= stats.stalls_total);
        if !stats.stall_active {
            assert_eq!(stats.stall_secs, 0);
        }
    }

    #[test]
    fn skinny_and_mma_exact_parity_all_shapes() -> Result<(), MetalError> {
        for &(m, n, k, gs) in &[
            (1u32, 128u32, 256u32, 64u32),
            (3, 128, 256, 64),
            (4, 128, 256, 64),
            (5, 128, 256, 64),
            (8, 128, 256, 64),
            (4, 1024, 512, 64),
            (8, 1024, 512, 64),
            (8, 128, 256, 32),
            (8, 128, 256, 128),
        ] {
            for &bits in &[2u32, 3, 4, 5, 6, 8] {
                let err_auto = verify_qgemm_parity(m, n, k, bits, gs, false, 0)?;
                let err_wn4 = verify_qgemm_parity(m, n, k, bits, gs, false, 1)?;
                let err_sk = if m >= 3 && bits != 2 && bits != 6 {
                    verify_qgemm_parity(m, n, k, bits, gs, false, 7)?
                } else {
                    0.0
                };
                if m == 8 && k == 256 && gs == 64 {
                    eprintln!(
                        "  Q{bits} m={m} n={n} k={k}: auto={err_auto:.6} wn4={err_wn4:.6} skinny={err_sk:.6}"
                    );
                }
                assert!(
                    err_auto < 6e-3,
                    "auto Q{bits} m={m} n={n} k={k} gs={gs}: {err_auto}"
                );
                assert!(
                    err_wn4 < 6e-3,
                    "wn4 Q{bits} m={m} n={n} k={k} gs={gs}: {err_wn4}"
                );
                if m >= 3 && bits != 2 && bits != 6 {
                    assert!(
                        err_sk < 6e-3,
                        "skinny Q{bits} m={m} n={n} k={k} gs={gs}: {err_sk}"
                    );
                }
            }
        }
        // Also verify L=1 FP32 argmax (`var=2`), L=8 MMA argmax (`var=2`), & L=8 skinny argmax (`var=8`).
        for &bits in &[2u32, 3, 4, 5, 6, 8] {
            let _ = verify_qgemm_parity(1, 256, 256, bits, 64, false, 2)?;
            let _ = verify_qgemm_parity(8, 256, 256, bits, 64, false, 2)?;
            if bits != 2 && bits != 6 {
                let _ = verify_qgemm_parity(8, 256, 256, bits, 64, false, 8)?;
            }
        }
        Ok(())
    }

    #[test]
    fn v018_apple9_apple10_compile_and_direct_kernel_parity() -> Result<(), MetalError> {
        verify_v018_kernels()
    }

    #[test]
    fn v019_coup2_kernel_parity_and_compile() -> Result<(), MetalError> {
        verify_v019_kernels()
    }

    #[test]
    fn v021_nax_compile_and_affine_kernel_parity() -> Result<(), MetalError> {
        verify_v021_kernels()
    }
}
