//! `cxx` FFI bridge for the lock-free Metal 4 GPU queue-wait / stall telemetry.

#[allow(unsafe_code, missing_docs, clippy::similar_names)]
#[cxx::bridge(namespace = "oxil::metal")]
pub(crate) mod raw_gpu {
    struct GpuQueueStatsRaw {
        last_wait_secs: u64,
        max_wait_secs: u64,
        stalls_total: u64,
        stalls_survived: u64,
        wait_timeouts: u64,
        recoveries: u64,
        inflight_commits: u64,
        timeout_cap_secs: u64,
        stall_secs: u64,
        stall_active: bool,
    }

    unsafe extern "C++" {
        include!("oxil_gpu_telemetry.hpp");

        fn oxil_metal_gpu_queue_stats() -> GpuQueueStatsRaw;
        fn oxil_metal_set_m4_feedback(enabled: bool);
    }
}
